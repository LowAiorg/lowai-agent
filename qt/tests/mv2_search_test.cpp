#include "mv2_search.h"

#include <QJsonDocument>
#include <QtTest>

namespace {
QJsonObject frame(const QString &id, const QJsonArray &messages,
                  const QJsonObject &memory = {}) {
    QJsonObject record{{"id", id}, {"messages", messages}};
    if (!memory.isEmpty()) record.insert("memory", memory);
    const auto bytes = QJsonDocument(record).toJson(QJsonDocument::Compact);
    return QJsonObject{{"contenido_base64", QString::fromLatin1(bytes.toBase64())}};
}

QJsonObject message(const QString &role, const QString &text,
                    const QString &timestamp = {}) {
    QJsonObject object{{"role", role}, {"content", text}};
    if (!timestamp.isEmpty()) object.insert("timestamp", timestamp);
    return object;
}

QJsonObject report() {
    const QJsonObject catMemory{{"cat", QJsonObject{{"value", "Nube"},
                                                   {"updated", "2026-12-12T10:00:00Z"}}}};
    const QJsonObject cat = frame("conv-a", {
        message("user", "Mi gato se llama Nube.", "2026-12-12T10:00:00Z"),
        message("assistant", "Qué bonito nombre.", "2026-12-12T10:00:01Z"),
        message("user", "El mar está cerca de casa.", "2026-12-12T10:01:00Z"),
    }, catMemory);
    const QJsonObject dog = frame("conv-b", {
        message("user", "Mi perro se llama Rex.", "2026-12-12T11:00:00Z"),
        message("assistant", "Vale.", "2026-12-12T11:00:01Z"),
    }, QJsonObject{{"dog", QJsonObject{{"value", "Rex"},
                                       {"updated", "2026-12-12T11:00:00Z"}}}});
    const QJsonObject core = frame("core", {message("user", "gato irrelevante")});
    return QJsonObject{{"segmentos", QJsonArray{
        QJsonObject{{"segmento", "core"}, {"frames", QJsonArray{core}}},
        QJsonObject{{"segmento", "conversation_segments/chat.mv2"},
                    {"frames", QJsonArray{cat, dog}}},
    }}};
}
}  // namespace

class Mv2SearchTest : public QObject {
    Q_OBJECT
private slots:
    void extractsOnlyConversations();
    void ranksByRelevance();
    void handlesEmptyAndLimit();
    void mergesFramesWithSameId();
};

void Mv2SearchTest::extractsOnlyConversations() {
    const auto conversations = extractMv2Conversations(report());
    QCOMPARE(conversations.size(), 2);
    QCOMPARE(conversations[0].id, QString("conv-a"));
    QCOMPARE(conversations[0].firstMessage, QString("Mi gato se llama Nube."));
    QCOMPARE(conversations[0].history.size(), 3);
    QCOMPARE(conversations[0].memory.value("cat").toObject().value("value").toString(),
             QString("Nube"));
    QCOMPARE(conversations[1].id, QString("conv-b"));
    QCOMPARE(conversations[1].title, QString("Mi perro se llama Rex."));
}

void Mv2SearchTest::ranksByRelevance() {
    const auto conversations = extractMv2Conversations(report());
    const auto cat = searchMv2Conversations(conversations, "gato");
    QCOMPARE(cat.size(), 1);
    QCOMPARE(conversations[cat.first().index].id, QString("conv-a"));
    QVERIFY(cat.first().score > 0.0);
    QVERIFY(cat.first().snippet.contains("gato", Qt::CaseInsensitive));
    qInfo() << "query=gato" << "id=conv-a" << "score=" << cat.first().score
            << "snippet=" << cat.first().snippet;

    const auto dog = searchMv2Conversations(conversations, "PERRO");
    QCOMPARE(dog.size(), 1);
    QCOMPARE(conversations[dog.first().index].id, QString("conv-b"));

    const auto folded = searchMv2Conversations(conversations, "núbe");
    QCOMPARE(folded.size(), 1);
    QCOMPARE(conversations[folded.first().index].id, QString("conv-a"));

    QVERIFY(searchMv2Conversations(conversations, "archivo").isEmpty());
}

void Mv2SearchTest::handlesEmptyAndLimit() {
    const auto conversations = extractMv2Conversations(report());
    const auto all = searchMv2Conversations(conversations, "");
    QCOMPARE(all.size(), 2);
    QCOMPARE(searchMv2Conversations(conversations, "", 1).size(), 1);
    QVERIFY(searchMv2Conversations({}, "gato").isEmpty());
}

void Mv2SearchTest::mergesFramesWithSameId() {
    const auto first = frame("same", {message("user", "primera parte")});
    const auto second = frame("same", {message("user", "segunda parte")});
    const QJsonObject merged{{"segmentos", QJsonArray{
        QJsonObject{{"segmento", "conversation_segments/chat.mv2"},
                    {"frames", QJsonArray{first, second}}}}}};
    const auto conversations = extractMv2Conversations(merged);
    QCOMPARE(conversations.size(), 1);
    QCOMPARE(conversations.first().history.size(), 2);
    QVERIFY(conversations.first().text.contains("segunda parte"));
}

QTEST_MAIN(Mv2SearchTest)
#include "mv2_search_test.moc"
