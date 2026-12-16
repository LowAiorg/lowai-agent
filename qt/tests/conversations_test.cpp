#include "conversations.h"
#include "mv2_preflight.h"
#include "mv2_writer.h"

#include <QFile>
#include <QJsonDocument>
#include <QProcess>
#include <QTemporaryDir>
#include <QtTest>

class ConversationsTest : public QObject {
    Q_OBJECT
private slots:
    void persistsAndSelects();
    void readsMvpAndPreservesMetadata();
    void corruptAndInvalidFilesStayUntouched();
    void failedSaveDoesNotChangeMemory();
    void importsPreviewAtomically();
    void importsMvpIdempotently();
    void persistsMemoryAndForgets();
    void fusesMemoryAcrossConversations();
    void clearsMessagesKeepingMemory();
    void reopensMv2AfterRestart();
};

void ConversationsTest::persistsAndSelects() {
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    const auto path = directory.filePath("conversations");
    Conversations store(path);
    QString error;
    QVERIFY2(store.load(&error), qPrintable(error));
    QVERIFY2(store.create("Primera", &error), qPrintable(error));
    const auto first = store.active().value("id").toString();
    QVERIFY2(store.append("user", "pingüino, 日本語", &error), qPrintable(error));
    QVERIFY2(store.setTitle("  Título   nuevo  ", &error), qPrintable(error));
    QVERIFY2(store.create("Segunda", &error), qPrintable(error));
    QVERIFY2(store.append("assistant", "respuesta", &error), qPrintable(error));
    QCOMPARE(store.list().size(), 2);
    QVERIFY(store.select(first));
    QCOMPARE(store.active().value("title").toString(), QString("Título nuevo"));
    QCOMPARE(store.active().value("messages").toArray().first().toObject().value("text").toString(), QString("pingüino, 日本語"));
    QCOMPARE(QFile::permissions(path) & (QFileDevice::ReadGroup | QFileDevice::ReadOther), QFileDevice::Permissions());
    QCOMPARE(QFile::permissions(path + "/" + first + ".json") & (QFileDevice::ReadGroup | QFileDevice::ReadOther), QFileDevice::Permissions());
    Conversations restored(path);
    QVERIFY2(restored.load(&error), qPrintable(error));
    QVERIFY(restored.select(first));
    QCOMPARE(restored.active().value("messages").toArray().size(), 1);
}

void ConversationsTest::readsMvpAndPreservesMetadata() {
    QTemporaryDir directory;
    const QString id = "a0f27c75-4af7-4e31-af61-b5f1a4d5e617";
    QFile file(directory.filePath(id + ".json"));
    QVERIFY(file.open(QIODevice::WriteOnly));
    file.write(R"({"version":1,"id":"a0f27c75-4af7-4e31-af61-b5f1a4d5e617","title":"MVP","created":"2026-01-01T10:00:00+00:00","updated":"2026-01-01T10:00:01+00:00","messages":[{"id":"m1","role":"user","text":"hola","timestamp":"2026-01-01T10:00:00+00:00","source":"original"}]})");
    file.close();
    Conversations store(directory.path());
    QString error;
    QVERIFY2(store.load(&error), qPrintable(error));
    QVERIFY(store.select(id));
    QVERIFY2(store.append("assistant", "¡Hola!", &error), qPrintable(error));
    const auto messages = store.active().value("messages").toArray();
    QCOMPARE(messages.size(), 2);
    QCOMPARE(messages.first().toObject().value("source").toString(), QString("original"));
    QFile saved(file.fileName());
    QVERIFY(saved.open(QIODevice::ReadOnly));
    const auto object = QJsonDocument::fromJson(saved.readAll()).object();
    QCOMPARE(object.value("version").toInt(), 1);
    QCOMPARE(object.value("id").toString(), id);
}

void ConversationsTest::corruptAndInvalidFilesStayUntouched() {
    QTemporaryDir directory;
    QFile corrupt(directory.filePath("broken.json"));
    QVERIFY(corrupt.open(QIODevice::WriteOnly));
    corrupt.write("{invalid"); corrupt.close();
    QFile unsafe(directory.filePath("unsafe.json"));
    QVERIFY(unsafe.open(QIODevice::WriteOnly));
    const QByteArray original = R"({"version":1,"id":"../../escape","messages":[]})";
    unsafe.write(original); unsafe.close();
    Conversations store(directory.path());
    QVERIFY(store.load());
    QCOMPARE(store.list().size(), 0);
    QVERIFY(store.create("Nueva"));
    QVERIFY(corrupt.open(QIODevice::ReadOnly));
    QCOMPARE(corrupt.readAll(), QByteArray("{invalid"));
    QVERIFY(unsafe.open(QIODevice::ReadOnly));
    QCOMPARE(unsafe.readAll(), original);
}

void ConversationsTest::failedSaveDoesNotChangeMemory() {
    QTemporaryDir directory;
    Conversations store(directory.filePath("conversations"));
    QVERIFY(store.load());
    QVERIFY(store.create("Primera"));
    const auto before = store.active();
    const auto path = directory.filePath("conversations");
    QVERIFY(QDir(path).removeRecursively());
    QString error;
    QVERIFY(!store.append("user", "no se debe guardar", &error));
    QVERIFY(!error.isEmpty());
    QCOMPARE(store.active(), before);
}

void ConversationsTest::importsPreviewAtomically() {
    QTemporaryDir directory;
    Conversations store(directory.path());
    QVERIFY(store.load());
    QString error;
    const QJsonArray invalid{QJsonObject{{"role", "user"}, {"text", "hola"}}, QJsonObject{{"role", "desconocido"}, {"text", "x"}}};
    QVERIFY(!store.importPreview(invalid, &error));
    QVERIFY(store.list().isEmpty());
    QCOMPARE(QDir(directory.path()).entryList({"*.json"}, QDir::Files).size(), 0);
    const QJsonArray valid{QJsonObject{{"role", "user"}, {"text", "hola"}}, QJsonObject{{"role", "assistant"}, {"text", "respuesta"}}};
    QVERIFY2(store.importPreview(valid, &error), qPrintable(error));
    QCOMPARE(store.active().value("messages").toArray().size(), 2);
    Conversations restored(directory.path());
    QVERIFY(restored.load());
    QCOMPARE(restored.list().size(), 1);
}

void ConversationsTest::importsMvpIdempotently() {
    QTemporaryDir sourceDirectory, destinationDirectory, freshDirectory;
    QVERIFY(sourceDirectory.isValid() && destinationDirectory.isValid() && freshDirectory.isValid());
    const QString id = "a0f27c75-4af7-4e31-af61-b5f1a4d5e617";
    const QByteArray original = R"({"version":1,"id":"a0f27c75-4af7-4e31-af61-b5f1a4d5e617","title":"MVP","created":"2026-01-01T10:00:00+00:00","updated":"2026-01-01T10:00:01+00:00","messages":[{"id":"m1","role":"user","text":"hola","timestamp":"2026-01-01T10:00:00+00:00","source":"original"}]})";
    QFile source(sourceDirectory.filePath(id + ".json")); QVERIFY(source.open(QIODevice::WriteOnly));
    source.write(original); source.close();
    QFile invalid(sourceDirectory.filePath("invalido.json")); QVERIFY(invalid.open(QIODevice::WriteOnly));
    invalid.write("{"); invalid.close();

    const QByteArray existingContent = R"({"version":1,"id":"a0f27c75-4af7-4e31-af61-b5f1a4d5e617","title":"Propia","created":"2026-01-02T10:00:00+00:00","updated":"2026-01-02T10:00:01+00:00","messages":[]})";
    QFile existing(destinationDirectory.filePath(id + ".json")); QVERIFY(existing.open(QIODevice::WriteOnly));
    existing.write(existingContent); existing.close();
    Conversations store(destinationDirectory.path());
    QVERIFY(store.load());
    Conversations::ImportSummary summary;
    QString error;
    QVERIFY2(store.importMvp(sourceDirectory.path(), &summary, &error), qPrintable(error));
    QCOMPARE(summary.imported, 0);
    QCOMPARE(summary.skipped, 1);
    QCOMPARE(summary.invalid, 1);
    QVERIFY(existing.open(QIODevice::ReadOnly));
    QCOMPARE(existing.readAll(), existingContent);
    QVERIFY(source.open(QIODevice::ReadOnly));
    QCOMPARE(source.readAll(), original);

    Conversations fresh(freshDirectory.path());
    QVERIFY(fresh.load());
    QVERIFY2(fresh.importMvp(sourceDirectory.path(), &summary, &error), qPrintable(error));
    QCOMPARE(summary.imported, 1);
    QCOMPARE(summary.skipped, 0);
    QCOMPARE(summary.invalid, 1);
    QVERIFY(fresh.select(id));
    QCOMPARE(fresh.active().value("title").toString(), QString("MVP"));
    QCOMPARE(fresh.active().value("messages").toArray().first().toObject().value("source").toString(), QString("original"));
    const auto imported = freshDirectory.filePath(id + ".json");
    QCOMPARE(QFile::permissions(imported) & (QFileDevice::ReadGroup | QFileDevice::ReadOther), QFileDevice::Permissions());
    QVERIFY2(fresh.importMvp(sourceDirectory.path(), &summary, &error), qPrintable(error));
    QCOMPARE(summary.imported, 0);
    QCOMPARE(summary.skipped, 1);
    QCOMPARE(summary.invalid, 1);

    Conversations same(sourceDirectory.path());
    QVERIFY(same.load());
    QVERIFY(!same.importMvp(sourceDirectory.path(), &summary, &error));
    QVERIFY(!error.isEmpty());
}

void ConversationsTest::persistsMemoryAndForgets() {
    QTemporaryDir directory;
    const auto path = directory.filePath("conversations");
    Conversations store(path);
    QVERIFY(store.load());
    QVERIFY(store.create("Memoria"));
    const auto id = store.active().value("id").toString();
    QString error;
    const QJsonObject memory{
        {"name", QJsonObject{{"value", "Nube"}, {"updated", "2026-12-12T10:00:00Z"}}},
        {"cat", QJsonObject{{"value", "Luna"}, {"updated", "2026-12-12T10:00:01Z"}}},
        {"unknown", QJsonObject{{"value", "ignorado"}, {"updated", "2026-12-12T10:00:02Z"}}},
        {"trip", QJsonObject{{"value", QString(400, 'x')}, {"updated", "2026-12-12T10:00:03Z"}}},
    };
    QVERIFY2(store.setMemory(memory, &error), qPrintable(error));
    QCOMPARE(store.memory().value("name").toObject().value("value").toString(), QString("Nube"));
    QCOMPARE(store.memory().value("trip").toObject().value("value").toString().size(), 200);
    QVERIFY(!store.memory().contains("unknown"));
    QVERIFY(store.memoryForget().isEmpty());
    QVERIFY2(store.forgetMemory({"cat", "unknown"}, &error), qPrintable(error));
    QVERIFY(!store.memory().contains("cat"));
    QVERIFY(!store.memoryForget().value("cat").toString().isEmpty());
    QVERIFY(!store.memoryForget().contains("unknown"));

    Conversations restored(path);
    QVERIFY2(restored.load(&error), qPrintable(error));
    QVERIFY(restored.select(id));
    QCOMPARE(restored.memory().value("name").toObject().value("value").toString(), QString("Nube"));
    QVERIFY(!restored.memory().contains("cat"));
    QVERIFY(!restored.memoryForget().value("cat").toString().isEmpty());
}

void ConversationsTest::fusesMemoryAcrossConversations() {
    QTemporaryDir directory;
    Conversations store(directory.filePath("conversations"));
    QVERIFY(store.load());
    QVERIFY(store.create("A"));
    QVERIFY(store.setMemory({
        {"cat", QJsonObject{{"value", "Nube"}, {"updated", "2026-12-12T10:00:00.000Z"}}},
        {"name", QJsonObject{{"value", "Ana"}, {"updated", "2026-12-12T10:00:00.000Z"}}},
    }));
    QVERIFY(store.create("B"));
    QVERIFY(store.setMemory({
        {"cat", QJsonObject{{"value", "Luna"}, {"updated", "2026-12-12T10:02:00.000Z"}}},
        {"dog", QJsonObject{{"value", "Rex"}, {"updated", "2026-12-12T10:01:00.000Z"}}},
    }));
    QVERIFY(store.create("C"));
    QVERIFY(store.setMemory({
        {"cat", QJsonObject{{"value", "Sol"}, {"updated", "2026-12-12T10:03:00.000Z"}}},
    }));
    QVERIFY(store.forgetMemory({"cat"}));

    const auto fused = store.fusedMemory();
    QCOMPARE(fused.value("cat").toObject().value("value").toString(), QString("Luna"));
    QCOMPARE(fused.value("name").toObject().value("value").toString(), QString("Ana"));
    QCOMPARE(fused.value("dog").toObject().value("value").toString(), QString("Rex"));
    QVERIFY(!fused.value("cat").toObject().value("updated").toString().isEmpty());
}

void ConversationsTest::clearsMessagesKeepingMemory() {
    QTemporaryDir directory;
    Conversations store(directory.filePath("conversations"));
    QVERIFY(store.load());
    QVERIFY(store.create("Limpiar"));
    const auto id = store.active().value("id").toString();
    QVERIFY(store.append("user", "hola"));
    QVERIFY(store.append("assistant", "respuesta"));
    QVERIFY(store.setMemory({{"cat", QJsonObject{{"value", "Luna"}, {"updated", "2026-12-12T10:00:00Z"}}}}));
    QString error;
    QVERIFY2(store.clearActive(&error), qPrintable(error));
    QVERIFY(store.active().value("messages").toArray().isEmpty());
    QCOMPARE(store.memory().value("cat").toObject().value("value").toString(), QString("Luna"));
    Conversations restored(directory.filePath("conversations"));
    QVERIFY2(restored.load(&error), qPrintable(error));
    QVERIFY(restored.select(id));
    QVERIFY(restored.active().value("messages").toArray().isEmpty());
    QCOMPARE(restored.memory().value("cat").toObject().value("value").toString(), QString("Luna"));
}

void ConversationsTest::reopensMv2AfterRestart() {
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    const QJsonObject record{
        {"id", "mv2-conv"},
        {"title", "Memoria MV2"},
        {"messages", QJsonArray{
            QJsonObject{{"role", "user"}, {"content", "hola"}, {"timestamp", "2026-12-12T10:00:00Z"}},
            QJsonObject{{"role", "assistant"}, {"content", "respuesta"}, {"timestamp", "2026-12-12T10:00:01Z"}},
        }},
    };
    const QJsonObject frame{
        {"timestamp", 1},
        {"contenido_base64", QString::fromLatin1(
            QJsonDocument(record).toJson(QJsonDocument::Compact).toBase64())},
    };
    const QJsonObject data{{"ok", true},
                           {"segmentos", QJsonArray{
                               QJsonObject{{"segmento", "core"}, {"frames", QJsonArray{}}},
                               QJsonObject{{"segmento", "conversation_segments/chat.mv2"},
                                           {"frames", QJsonArray{frame}}}}}};
    const auto memory = directory.filePath("memory");
    QVERIFY(recreateMv2Memory(memory, data).isEmpty());
    const auto report = inspectMv2Memory(memory, true);
    QVERIFY(report.value("ok").toBool());

    QJsonArray history;
    for (const auto &segmentValue : report.value("segmentos").toArray()) {
        const auto segment = segmentValue.toObject();
        if (!segment.value("segmento").toString().startsWith("conversation_segments/"))
            continue;
        for (const auto &frameValue : segment.value("frames").toArray()) {
            const auto bytes = QByteArray::fromBase64(
                frameValue.toObject().value("contenido_base64").toString().toLatin1());
            const auto saved = QJsonDocument::fromJson(bytes).object();
            for (const auto &messageValue : saved.value("messages").toArray()) {
                const auto message = messageValue.toObject();
                history.append(QJsonObject{{"role", message.value("role")},
                                           {"text", message.value("content")},
                                           {"timestamp", message.value("timestamp")}});
            }
        }
    }
    QCOMPARE(history.size(), 2);

    const auto conversations = directory.filePath("conversations");
    {
        Conversations store(conversations);
        QVERIFY(store.load());
        QString error;
        QVERIFY2(store.importPreview(history, &error, "Restaurada"), qPrintable(error));
        QCOMPARE(store.list().size(), 1);
    }
    Conversations reopened(conversations);
    QString error;
    QVERIFY2(reopened.load(&error), qPrintable(error));
    QCOMPARE(reopened.list().size(), 1);
    QCOMPARE(reopened.active().value("title").toString(), QString("Restaurada"));
    QCOMPARE(reopened.active().value("messages").toArray().size(), 2);
    QCOMPARE(reopened.active().value("messages").toArray().first().toObject()
                 .value("text").toString(),
             QString("hola"));
}

QTEST_MAIN(ConversationsTest)
#include "conversations_test.moc"
