#include "conversations.h"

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

QTEST_MAIN(ConversationsTest)
#include "conversations_test.moc"
