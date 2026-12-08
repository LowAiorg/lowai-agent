#include "mv2_preflight.h"

#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QTemporaryDir>
#include <QtEndian>
#include <QtTest>
#include <blake3.h>

namespace {
QByteArray fixture() {
    QByteArray data(4096, '\0');
    data.replace(0, 4, QByteArray("MV2\0", 4));
    auto *header = reinterpret_cast<uchar *>(data.data());
    qToLittleEndian<quint16>(0x0201, header + 4);
    header[6] = 2; header[7] = 1;
    qToLittleEndian<quint64>(4097, header + 8);
    qToLittleEndian<quint64>(4096, header + 16);
    qToLittleEndian<quint64>(1, header + 24);
    const QByteArray toc(24, 'a');
    data += QByteArray("x", 1) + toc;
    QByteArray footer(56, '\0'); footer.replace(0, 8, "MV2FOOT!");
    qToLittleEndian<quint64>(quint64(toc.size()), reinterpret_cast<uchar *>(footer.data()) + 8);
    blake3_hasher hasher; blake3_hasher_init(&hasher); blake3_hasher_update(&hasher, toc.constData(), size_t(toc.size()));
    unsigned char digest[BLAKE3_OUT_LEN]; blake3_hasher_finalize(&hasher, digest, sizeof(digest));
    footer.replace(16, 32, QByteArray(reinterpret_cast<const char *>(digest), sizeof(digest)));
    return data + footer;
}
bool write(const QString &path, const QByteArray &data) {
    QFile file(path);
    return file.open(QIODevice::WriteOnly) && file.write(data) == data.size();
}
}

class Mv2PreflightTest : public QObject {
    Q_OBJECT
private slots:
    void verifiesManifestAndDetectsCorruption();
    void refusesUnsafeNamesAndSymlinks();
    void blake3KnownVector();
};

void Mv2PreflightTest::blake3KnownVector() {
    blake3_hasher hasher; blake3_hasher_init(&hasher); blake3_hasher_update(&hasher, "abc", 3);
    unsigned char digest[BLAKE3_OUT_LEN]; blake3_hasher_finalize(&hasher, digest, sizeof(digest));
    QCOMPARE(QByteArray(reinterpret_cast<const char *>(digest), sizeof(digest)).toHex(),
             QByteArray("6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"));
}

void Mv2PreflightTest::verifiesManifestAndDetectsCorruption() {
    QTemporaryDir directory; QVERIFY(directory.isValid());
    QVERIFY(QDir().mkdir(directory.filePath("conversations")));
    const auto bytes = fixture();
    QVERIFY(write(directory.filePath("core.mv2"), bytes));
    const auto path = directory.filePath("conversations/uno.mv2");
    QVERIFY(write(path, bytes));
    const auto hash = QString::fromLatin1(QCryptographicHash::hash(bytes, QCryptographicHash::Sha256).toHex());
    const QJsonObject entry{{"filename", "uno.mv2"}, {"size_bytes", bytes.size()}, {"checksum", hash}};
    const QJsonObject manifest{{"version", "1.0.0"}, {"core_segment", "core.mv2"},
        {"conversation_segments", QJsonArray{entry}}, {"knowledge_segments", QJsonArray()}, {"archived_segments", QJsonArray()}};
    const auto manifestData = QJsonDocument(manifest).toJson();
    QVERIFY(write(directory.filePath("manifest.json"), manifestData));
    auto result = inspectMv2Memory(directory.path());
    QVERIFY2(result.value("ok").toBool(), qPrintable(QString::fromUtf8(QJsonDocument(result).toJson())));
    QCOMPARE(result.value("segmentos_comprobados").toInt(), 2);
    QCOMPARE(result.value("sha256_verificados").toInt(), 1);
    auto altered = bytes; altered[4096] = 'y'; QVERIFY(write(path, altered));
    result = inspectMv2Memory(directory.path());
    QVERIFY(!result.value("ok").toBool());
    QVERIFY(QJsonDocument(result).toJson().contains("SHA-256"));
    auto tocAltered = bytes; tocAltered[4097] = 'z'; QVERIFY(write(path, tocAltered));
    auto updated = manifest;
    auto badEntry = entry;
    badEntry.insert("checksum", QString::fromLatin1(QCryptographicHash::hash(tocAltered, QCryptographicHash::Sha256).toHex()));
    updated.insert("conversation_segments", QJsonArray{badEntry});
    QVERIFY(write(directory.filePath("manifest.json"), QJsonDocument(updated).toJson()));
    result = inspectMv2Memory(directory.path());
    QVERIFY(!result.value("ok").toBool());
    QVERIFY(QJsonDocument(result).toJson().contains("BLAKE3"));
    QVERIFY(write(directory.filePath("manifest.json"), manifestData));
    QFile saved(directory.filePath("manifest.json")); QVERIFY(saved.open(QIODevice::ReadOnly)); QCOMPARE(saved.readAll(), manifestData);
}

void Mv2PreflightTest::refusesUnsafeNamesAndSymlinks() {
    QTemporaryDir directory, outside; QVERIFY(directory.isValid());
    QVERIFY(QDir().mkdir(directory.filePath("conversations")));
    const auto bytes = fixture();
    QVERIFY(write(directory.filePath("core.mv2"), bytes));
    QVERIFY(write(outside.filePath("outside.mv2"), bytes));
    QVERIFY(QFile::link(outside.filePath("outside.mv2"), directory.filePath("conversations/link.mv2")));
    const auto hash = QString::fromLatin1(QCryptographicHash::hash(bytes, QCryptographicHash::Sha256).toHex());
    const QJsonArray entries{QJsonObject{{"filename", "../outside.mv2"}, {"size_bytes", bytes.size()}, {"checksum", hash}},
                             QJsonObject{{"filename", "link.mv2"}, {"size_bytes", bytes.size()}, {"checksum", hash}}};
    const QJsonObject manifest{{"version", "1.0.0"}, {"core_segment", "core.mv2"},
        {"conversation_segments", entries}, {"knowledge_segments", QJsonArray()}, {"archived_segments", QJsonArray()}};
    QVERIFY(write(directory.filePath("manifest.json"), QJsonDocument(manifest).toJson()));
    const auto result = inspectMv2Memory(directory.path());
    QVERIFY(!result.value("ok").toBool());
    QCOMPARE(result.value("errores").toArray().size(), 2);
}

QTEST_GUILESS_MAIN(Mv2PreflightTest)
#include "mv2_preflight_test.moc"
