#include "model_download.h"

#include <QCryptographicHash>
#include <QFile>
#include <QJsonDocument>
#include <QProcess>
#include <QTemporaryDir>
#include <QtTest>

class DownloadToolTest : public QObject {
    Q_OBJECT
private slots:
    void verifiesBothMagicAndDigest();
    void catalogAndExistingFile();
};

void DownloadToolTest::verifiesBothMagicAndDigest() {
    const QByteArray contents("GGUFcontenido");
    const auto sha = QCryptographicHash::hash(contents, QCryptographicHash::Sha256).toHex();
    QVERIFY(ModelDownload::validPayload(contents.left(4), sha, QString::fromLatin1(sha)));
    QVERIFY(!ModelDownload::validPayload("BAD!", sha, QString::fromLatin1(sha)));
    QVERIFY(!ModelDownload::validPayload("GGUF", sha, QString(64, '0')));
}

void DownloadToolTest::catalogAndExistingFile() {
    const auto executable = QCoreApplication::arguments().at(1);
    QProcess list;
    list.start(executable, {"--list"});
    QVERIFY(list.waitForFinished(10000)); QCOMPARE(list.exitCode(), 0);
    QVERIFY(QJsonDocument::fromJson(list.readAllStandardOutput()).isArray());
    QTemporaryDir directory;
    QFile existing(directory.filePath("qwen2.5-1.5b.gguf"));
    QVERIFY(existing.open(QIODevice::WriteOnly)); existing.write("original"); existing.close();
    QProcess download;
    download.start(executable, {"--id", "qwen2.5-1.5b", "--directory", directory.path()});
    QVERIFY(download.waitForFinished(10000)); QVERIFY(download.exitCode() != 0);
    QVERIFY(existing.open(QIODevice::ReadOnly)); QCOMPARE(existing.readAll(), QByteArray("original"));
    existing.close();
    QProcess verify;
    verify.start(executable, {"--id", "qwen2.5-1.5b", "--directory", directory.path(), "--verify"});
    QVERIFY(verify.waitForFinished(10000)); QVERIFY(verify.exitCode() != 0);
    QVERIFY(existing.open(QIODevice::ReadOnly)); QCOMPARE(existing.readAll(), QByteArray("original"));
}

int main(int argc, char **argv) {
    QCoreApplication app(argc, argv);
    if (argc != 2) return 2;
    DownloadToolTest test;
    char name[] = "download-tool-test";
    char *args[] = {name, nullptr};
    return QTest::qExec(&test, 1, args);
}
#include "download_tool_test.moc"
