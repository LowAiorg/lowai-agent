#include "backend.h"
#include "tool_proposal.h"

#include <QSignalSpy>
#include <QtTest>

class RealModelTest : public QObject {
    Q_OBJECT
private slots:
    void chatAndPlan();
};

void RealModelTest::chatAndPlan() {
    const auto executable = qEnvironmentVariable("GENESYS_TEST_BACKEND");
    if (executable.isEmpty()) QSKIP("Prueba real opcional: configura GENESYS_TEST_BACKEND y GENESYS_HOME aislado.");
    Backend backend;
    QSignalSpy answers(&backend, &Backend::answerReceived);
    QSignalSpy plans(&backend, &Backend::planReceived);
    QSignalSpy indexed(&backend, &Backend::indexCompleted);
    QSignalSpy errors(&backend, &Backend::requestFailed);
    backend.start(executable);
    QTRY_VERIFY_WITH_TIMEOUT(backend.ready(), 120000);
    QVERIFY(backend.sendChat("Responde en una frase: ¿qué es un archivo de texto?", {}));
    QTRY_VERIFY_WITH_TIMEOUT(answers.size() == 1 || errors.size() > 0, 120000);
    QVERIFY2(errors.isEmpty(), errors.isEmpty() ? "" : qPrintable(errors.first().first().toString()));
    QVERIFY(!answers.first().first().toString().trimmed().isEmpty());
    QVERIFY(!answers.first().first().toString().contains(QChar::ReplacementCharacter));
    QVERIFY(backend.sendPlan(ToolProposal::systemPrompt(), "Petición: lee el archivo hola.txt. Responde con JSON.", "test-real"));
    QTRY_VERIFY_WITH_TIMEOUT(plans.size() == 1 || errors.size() > 0, 120000);
    QVERIFY2(errors.isEmpty(), errors.isEmpty() ? "" : qPrintable(errors.first().first().toString()));
    const auto raw = plans.first().first().toString();
    const auto proposal = ToolProposal::parse(raw);
    QVERIFY2(proposal.valid, qPrintable("El modelo no devolvió un plan válido: " + raw.left(500)));
    const auto project = qEnvironmentVariable("GENESYS_TEST_INDEX_PROJECT");
    if (!project.isEmpty()) {
        QVERIFY(backend.supportsIndexing());
        QVERIFY(backend.indexProject(project));
        QTRY_VERIFY_WITH_TIMEOUT(indexed.size() == 1 || errors.size() > 0, 120000);
        QVERIFY2(errors.isEmpty(), errors.isEmpty() ? "" : qPrintable(errors.last().first().toString()));
        QVERIFY(indexed.first().first().toString().contains("Indexación terminada"));
    }
    const auto nextModel = qEnvironmentVariable("GENESYS_TEST_SWITCH_MODEL");
    if (!nextModel.isEmpty()) {
        QVERIFY(backend.supportsModelSelection());
        QVERIFY(backend.switchModel(nextModel));
        QTRY_VERIFY_WITH_TIMEOUT(backend.supportsModelSelection(), 120000);
        QVERIFY(backend.sendChat("Responde hola.", {}));
        QTRY_VERIFY_WITH_TIMEOUT(answers.size() == 2 || errors.size() > 0, 120000);
        QVERIFY2(errors.isEmpty(), errors.isEmpty() ? "" : qPrintable(errors.last().first().toString()));
        QVERIFY(!answers.last().first().toString().trimmed().isEmpty());
    }
}

QTEST_GUILESS_MAIN(RealModelTest)
#include "real_model_test.moc"
