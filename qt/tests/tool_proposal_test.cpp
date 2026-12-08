#include "tool_proposal.h"
#include <QtTest>

class ToolProposalTest : public QObject {
    Q_OBJECT
private slots:
    void acceptsKnownSchemas();
    void rejectsUntrustedProposals();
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

QTEST_MAIN(ToolProposalTest)
#include "tool_proposal_test.moc"
