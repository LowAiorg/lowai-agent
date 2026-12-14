#include "knowledge.h"

#include <QFile>
#include <QDir>
#include <QJsonDocument>
#include <QJsonObject>
#include <QTemporaryDir>
#include <QtTest>

class EngineKnowledgeTest : public QObject {
    Q_OBJECT
private slots:
    void retrievesWithoutModifyingAndHonorsDeletions();
    void failsClosedForInvalidTombstones();
    void searchesBothWithoutDuplicates();
    void ignoresUnrelatedChatAndFindsWholeTerms();
};

void EngineKnowledgeTest::ignoresUnrelatedChatAndFindsWholeTerms() {
    QTemporaryDir directory;
    QFile index(directory.filePath("knowledge_index.jsonl"));
    QVERIFY(index.open(QIODevice::WriteOnly));
    const QString content = "La creación de proyectos en Qt. Un osito. predispuesto. "
                            "color_azul. " + QString(2000, 'x') + " Clave_unica en C++.";
    index.write(QJsonDocument(QJsonObject{{"source", "manual"}, {"content", content}})
                    .toJson(QJsonDocument::Compact) + '\n');
    index.close();
    for (const auto &query : {"¿Qué es un oso?", "¿Qué color tiene la luna?", "de la", "puesto"}) {
        const auto result = retrieveKnowledge(directory.path(), query);
        QVERIFY2(result.ok, qPrintable(result.error));
        QVERIFY2(result.context.isEmpty(), query);
    }
    for (const auto &query : {"¿Qué es CLAVE_UNICA?", "C++"}) {
        const auto result = retrieveKnowledge(directory.path(), query);
        QVERIFY2(result.context.contains("Clave_unica"), query);
    }
    QVERIFY(retrieveKnowledge(directory.path(), "¿Qt?").context.contains("proyectos"));
    QVERIFY(retrieveKnowledge(directory.path(), "¡CREACIÓN!").context.contains("proyectos"));
}

void EngineKnowledgeTest::retrievesWithoutModifyingAndHonorsDeletions() {
    QTemporaryDir directory;
    QFile index(directory.filePath("knowledge_index.jsonl"));
    QVERIFY(index.open(QIODevice::WriteOnly));
    const auto one = QJsonDocument(QJsonObject{{"source", "manual/activo"}, {"content", "La clave color es azul."}}).toJson(QJsonDocument::Compact) + '\n';
    const auto two = QJsonDocument(QJsonObject{{"source", "manual/borrado"}, {"content", "La clave color es secreto."}}).toJson(QJsonDocument::Compact) + '\n';
    index.write(one + two); index.close();
    QFile tombstones(directory.filePath("knowledge_tombstones.jsonl"));
    QVERIFY(tombstones.open(QIODevice::WriteOnly)); tombstones.write("\"manual/borrado\"\n"); tombstones.close();
    const auto result = retrieveKnowledge(directory.path(), "color");
    QVERIFY2(result.ok, qPrintable(result.error));
    QVERIFY(result.context.contains("azul"));
    QVERIFY(!result.context.contains("secreto"));
    QVERIFY(index.open(QIODevice::ReadOnly)); QCOMPARE(index.readAll(), one + two);
}

void EngineKnowledgeTest::searchesBothWithoutDuplicates() {
    QTemporaryDir directory;
    const auto old = directory.filePath("old"), fresh = directory.filePath("fresh");
    QVERIFY(QDir().mkdir(old)); QVERIFY(QDir().mkdir(fresh));
    QFile a(old + "/knowledge_index.jsonl"); QVERIFY(a.open(QIODevice::WriteOnly));
    a.write("{\"source\":\"old\",\"content\":\"clave antiguo\"}\n"); a.close();
    QFile b(fresh + "/knowledge_index.jsonl"); QVERIFY(b.open(QIODevice::WriteOnly));
    b.write("{\"source\":\"new\",\"content\":\"clave nuevo\"}\n"); b.close();
    const auto both = retrieveKnowledgeSources(old, fresh, "clave");
    QVERIFY(both.ok); QVERIFY(both.context.contains("antiguo")); QVERIFY(both.context.contains("nuevo"));
    const auto same = retrieveKnowledgeSources(old, old, "clave");
    QCOMPARE(same.context.count("antiguo"), 1);
}

void EngineKnowledgeTest::failsClosedForInvalidTombstones() {
    QTemporaryDir directory;
    QFile index(directory.filePath("knowledge_index.jsonl")); QVERIFY(index.open(QIODevice::WriteOnly));
    index.write("{\"source\":\"a\",\"content\":\"palabra\"}\n"); index.close();
    QFile tombstones(directory.filePath("knowledge_tombstones.jsonl")); QVERIFY(tombstones.open(QIODevice::WriteOnly));
    tombstones.write("mal formado\n"); tombstones.close();
    const auto result = retrieveKnowledge(directory.path(), "palabra");
    QVERIFY(!result.ok); QVERIFY(result.context.isEmpty());
}

QTEST_GUILESS_MAIN(EngineKnowledgeTest)
#include "engine_knowledge_test.moc"
