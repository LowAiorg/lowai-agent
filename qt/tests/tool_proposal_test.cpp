#include "tool_proposal.h"
#include <QtTest>

class ToolProposalTest : public QObject {
    Q_OBJECT
private slots:
    void acceptsKnownSchemas();
    void rejectsUntrustedProposals();
    void routesExplicitFileCommands();
    void acceptsCatalogToolsAndRejectsBadArguments();
};

void ToolProposalTest::acceptsKnownSchemas() {
    const auto read = ToolProposal::parse(R"({"tool":"fs.read","args":{"path":"src/main.cpp"}})");
    QVERIFY(read.valid); QVERIFY(!read.final); QCOMPARE(read.name, QString("fs.read"));
    const auto final = ToolProposal::parse(R"({"final":"He terminado"})");
    QVERIFY(final.valid); QVERIFY(final.final);
}

void ToolProposalTest::rejectsUntrustedProposals() {
    QVERIFY(!ToolProposal::parse(R"({"tool":"shell.run","args":{"path":"."}})").valid);
    QVERIFY(!ToolProposal::parse(R"({"tool":"fs.read","args":{"path":"../.env"}})").valid);
    QVERIFY(!ToolProposal::parse(R"({"tool":"fs.read","args":{"path":"/etc/passwd"}})").valid);
    QVERIFY(!ToolProposal::parse(R"({"tool":"fs.create","args":{"path":"a","content":"x","extra":true}})").valid);
    QVERIFY(!ToolProposal::parse(R"({"final":"ok","tool":"fs.read","args":{"path":"a"}})").valid);
    QVERIFY(!ToolProposal::parse("```json\n{}\n```").valid);
}

void ToolProposalTest::routesExplicitFileCommands() {
    const auto list = ToolProposal::fastRoute("Lista los archivos del proyecto");
    QVERIFY(list.valid); QCOMPARE(list.name, QString("fs.list")); QCOMPARE(list.args.value("path").toString(), QString("."));
    const auto read = ToolProposal::fastRoute("Lee el archivo README.md");
    QVERIFY(read.valid); QCOMPARE(read.name, QString("fs.read")); QCOMPARE(read.args.value("path").toString(), QString("README.md"));
    const auto create = ToolProposal::fastRoute("Crea un archivo notas.txt con el texto hola");
    QVERIFY(create.valid); QCOMPARE(create.name, QString("fs.create"));
    QCOMPARE(create.args.value("path").toString(), QString("notas.txt"));
    QCOMPARE(create.args.value("content").toString(), QString("hola"));
    QVERIFY(!ToolProposal::fastRoute("¿Qué opinas de Lisboa?").valid);
    QVERIFY(!ToolProposal::fastRoute("Lee /etc/passwd").valid);
    QVERIFY(!ToolProposal::fastRoute("Resume qué contiene el archivo README.md").valid);
}

void ToolProposalTest::acceptsCatalogToolsAndRejectsBadArguments() {
    QVERIFY(ToolProposal::parse(R"json({"tool":"fs.delete","args":{"path":"notas.txt"}})json").valid);
    QVERIFY(ToolProposal::parse(R"json({"tool":"fs.edit","args":{"path":"a","old":"uno","new":"dos"}})json").valid);
    QVERIFY(ToolProposal::parse(R"json({"tool":"shell.run","args":{"command":"printf hola"}})json").valid);
    QVERIFY(ToolProposal::parse(R"json({"tool":"mcp.call","args":{"tool":"echo","args_json":"{}"}})json").valid);
    QVERIFY(!ToolProposal::parse(R"json({"tool":"fs.delete","args":{"path":"../x"}})json").valid);
    QVERIFY(!ToolProposal::parse(R"json({"tool":"shell.run","args":{"path":"."}})json").valid);
    QVERIFY(!ToolProposal::parse(R"json({"tool":"todo.write","args":{"items":[1]}})json").valid);
}

QTEST_MAIN(ToolProposalTest)
#include "tool_proposal_test.moc"
