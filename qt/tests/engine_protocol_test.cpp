#include <QJsonDocument>
#include <QJsonObject>
#include <QProcess>
#include <QProcessEnvironment>
#include <QTemporaryDir>
#include <QtTest>

class EngineProtocolTest : public QObject {
    Q_OBJECT
private slots:
    void missingModelReportsJsonError();
};

void EngineProtocolTest::missingModelReportsJsonError() {
    QProcess process;
    auto env = QProcessEnvironment::systemEnvironment();
    QTemporaryDir isolated;
    QVERIFY(isolated.isValid());
    env.insert("GENESYS_HOME", isolated.path());
    env.remove("GENESYS_CPP_MODEL");
    process.setProcessEnvironment(env);
    process.start(QCoreApplication::arguments().at(1), {});
    QVERIFY(process.waitForFinished(10000));
    QCOMPARE(process.exitCode(), 1);
    const auto event = QJsonDocument::fromJson(process.readAllStandardOutput()).object();
    QCOMPARE(event.value("type").toString(), QString("error"));
    QVERIFY(event.value("text").toString().contains("GENESYS_CPP_MODEL"));
}

int main(int argc, char **argv) {
    QCoreApplication app(argc, argv);
    if (argc != 2) return 2;
    EngineProtocolTest test;
    char name[] = "engine-protocol-test";
    char *args[] = {name, nullptr};
    return QTest::qExec(&test, 1, args);
}
#include "engine_protocol_test.moc"
