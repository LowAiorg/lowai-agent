#include "message_content.h"

#include <QtTest>

class MessageContentTest : public QObject {
    Q_OBJECT
private slots:
    void parsesCodeAndEscapesHtml();
    void splitsModelThinking();
    void unknownBlocksAndRemoteImagesAreInert();
};

void MessageContentTest::parsesCodeAndEscapesHtml() {
    const auto blocks = MessageContent::fromText("Hola <b>\n```cpp\nint x = 1 < 2;\n```\nFin");
    QCOMPARE(blocks.size(), 3);
    QCOMPARE(blocks[1].toObject().value("type").toString(), QString("code"));
    QCOMPARE(blocks[1].toObject().value("language").toString(), QString("cpp"));
    const auto html = MessageContent::asHtml(blocks);
    QVERIFY(html.contains("&lt;b&gt;"));
    QVERIFY(html.contains("int x = 1 &lt; 2;"));
    QVERIFY(!html.contains("<b>"));
}

void MessageContentTest::splitsModelThinking() {
    const auto reply = MessageContent::splitModelReply(" <think> Paso 1 </think>\nRespuesta");
    QCOMPARE(reply.answer, QString("Respuesta"));
    QCOMPARE(reply.thinking, QString("Paso 1"));
    const auto truncated = MessageContent::splitModelReply("<think>Texto truncado");
    QVERIFY(truncated.answer.isEmpty());
    QCOMPARE(truncated.thinking, QString("Texto truncado"));
    const QString code = "```xml\n<think>literal</think>\n```";
    QCOMPARE(MessageContent::splitModelReply(code).answer, code);
    QVERIFY(MessageContent::splitModelReply(code).thinking.isEmpty());
}

void MessageContentTest::unknownBlocksAndRemoteImagesAreInert() {
    const QJsonArray blocks{QJsonObject{{"type", "future"}, {"html", "<img src='https://example.com'>"}},
                            QJsonObject{{"type", "image"}, {"id", "https://example.com/image.png"}}};
    const auto html = MessageContent::asHtml(blocks);
    QVERIFY(!html.contains("https://"));
    QVERIFY(html.contains("no compatible"));
}

QTEST_MAIN(MessageContentTest)
#include "message_content_test.moc"
