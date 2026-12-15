#include "indexer.h"
#include "knowledge.h"

#include <QFile>
#include <QDir>
#include <QTemporaryDir>
#include <QtTest>

class EngineIndexerTest : public QObject {
    Q_OBJECT
private slots:
    void indexesIdempotentlyAndSkipsSecrets();
    void neverAdoptsLegacyIndex();
};

void EngineIndexerTest::indexesIdempotentlyAndSkipsSecrets() {
    QTemporaryDir directory;
    const auto project = directory.filePath("project");
    QVERIFY(QDir().mkdir(project));
    QFile text(project + "/manual.txt"); QVERIFY(text.open(QIODevice::WriteOnly)); text.write("palabra_unica zorrito"); text.close();
    QFile secret(project + "/.env"); QVERIFY(secret.open(QIODevice::WriteOnly)); secret.write("palabra_unica secreto"); secret.close();
    const auto index = directory.filePath("cpp-index");
    const auto first = indexProject(project, index);
    QVERIFY2(first.ok, qPrintable(first.text)); QVERIFY(first.text.contains("1 fragmentos nuevos"));
    const auto repeat = indexProject(project, index);
    QVERIFY2(repeat.ok, qPrintable(repeat.text)); QVERIFY(repeat.text.contains("0 fragmentos nuevos"));
    const auto result = retrieveKnowledge(index, "palabra_unica");
    QVERIFY2(result.ok, qPrintable(result.error)); QVERIFY(result.context.contains("zorrito")); QVERIFY(!result.context.contains("secreto"));
}

void EngineIndexerTest::neverAdoptsLegacyIndex() {
    QTemporaryDir directory;
    const auto index = directory.filePath("old"); QVERIFY(QDir().mkdir(index));
    QFile existing(index + "/knowledge_index.jsonl"); QVERIFY(existing.open(QIODevice::WriteOnly)); existing.write("original"); existing.close();
    const auto permissions = QFile::permissions(index);
    QFile file(directory.filePath("manual.txt")); QVERIFY(file.open(QIODevice::WriteOnly)); file.write("contenido"); file.close();
    const auto result = indexFile(file.fileName(), index);
    QVERIFY(!result.ok);
    QVERIFY(existing.open(QIODevice::ReadOnly)); QCOMPARE(existing.readAll(), QByteArray("original"));
    QCOMPARE(QFile::permissions(index), permissions);
    QVERIFY(!QFile::exists(index + "/.genesys-da-cpp.lock"));
}

QTEST_GUILESS_MAIN(EngineIndexerTest)
#include "engine_indexer_test.moc"
