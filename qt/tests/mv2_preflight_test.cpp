#include "mv2_preflight.h"
#include "mv2_frames.h"
#include "mv2_writer.h"

#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QTemporaryDir>
#include <QTemporaryFile>
#include <QtEndian>
#include <QtTest>
#include <blake3.h>

namespace {
QByteArray fixture(bool pendingWal = false, int walPayload = 3) {
    constexpr int walSize = 128;
    QByteArray data(4096, '\0');
    data.replace(0, 4, QByteArray("MV2\0", 4));
    auto *header = reinterpret_cast<uchar *>(data.data());
    qToLittleEndian<quint16>(0x0201, header + 4);
    header[6] = 2; header[7] = 1;
    qToLittleEndian<quint64>(4096 + walSize, header + 8);
    qToLittleEndian<quint64>(4096, header + 16);
    qToLittleEndian<quint64>(walSize, header + 24);
    QByteArray toc(64, '\0');
    blake3_hasher internal; blake3_hasher_init(&internal);
    blake3_hasher_update(&internal, toc.constData(), size_t(toc.size()));
    unsigned char internalHash[BLAKE3_OUT_LEN];
    blake3_hasher_finalize(&internal, internalHash, sizeof(internalHash));
    const QByteArray hash(reinterpret_cast<const char *>(internalHash), sizeof(internalHash));
    toc.replace(32, 32, hash);
    data.replace(48, 32, hash);
    QByteArray wal(walSize, '\0');
    if (pendingWal) {
        auto *raw = reinterpret_cast<uchar *>(wal.data());
        qToLittleEndian<quint64>(1, raw);
        qToLittleEndian<quint32>(quint32(walPayload), raw + 8);
        const QByteArray payload = walPayload == 3 ? QByteArray("abc")
                                                   : QByteArray(walPayload, 'a');
        blake3_hasher record; blake3_hasher_init(&record);
        blake3_hasher_update(&record, payload.constData(), size_t(payload.size()));
        unsigned char digest[BLAKE3_OUT_LEN];
        blake3_hasher_finalize(&record, digest, sizeof(digest));
        wal.replace(16, 32, QByteArray(reinterpret_cast<const char *>(digest), sizeof(digest)));
        wal.replace(48, payload.size(), payload);
    }
    data += wal + toc;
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
    void verifiesWalAndReportsPending();
    void readsAndVerifiesCanonicalFrame();
    void recreatesCommittedMemoryWithoutReplacement();
    void refusesExportIntoReadOnlyDirectory();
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
    auto altered = bytes; altered[100] = 'y'; QVERIFY(write(path, altered));
    result = inspectMv2Memory(directory.path());
    QVERIFY(!result.value("ok").toBool());
    QVERIFY(QJsonDocument(result).toJson().contains("SHA-256"));
    auto tocAltered = bytes; tocAltered[4096 + 128] = 'z'; QVERIFY(write(path, tocAltered));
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

void Mv2PreflightTest::verifiesWalAndReportsPending() {
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    const QJsonObject manifest{{"version", "1.0.0"}, {"core_segment", "core.mv2"},
        {"conversation_segments", QJsonArray()}, {"knowledge_segments", QJsonArray()},
        {"archived_segments", QJsonArray()}};
    QVERIFY(write(directory.filePath("manifest.json"), QJsonDocument(manifest).toJson()));
    auto bytes = fixture(true);
    const auto path = directory.filePath("core.mv2");
    QVERIFY(write(path, bytes));
    const auto result = inspectMv2Memory(directory.path());
    QVERIFY(result.value("ok").toBool());
    QCOMPARE(result.value("wal_registros_pendientes").toInt(), 1);
    bytes[48] = char(bytes.at(48) ^ 1);
    QVERIFY(write(path, bytes));
    QVERIFY(QJsonDocument(inspectMv2Memory(directory.path())).toJson().contains("BLAKE3 interno"));
    bytes = fixture(true);
    bytes[4096 + 48] = 'z';
    QVERIFY(write(path, bytes));
    QVERIFY(QJsonDocument(inspectMv2Memory(directory.path())).toJson().contains("BLAKE3 del registro WAL"));
    bytes = fixture(true);
    bytes[4096 + 120] = 'z';  // non-zero byte after the WAL terminator
    QVERIFY(write(path, bytes));
    QVERIFY(QJsonDocument(inspectMv2Memory(directory.path())).toJson().contains("terminador"));
    bytes = fixture(true, 72);  // valid record ends at byte 120, leaving 8 trailing bytes
    bytes[4096 + 120] = 'z';
    QVERIFY(write(path, bytes));
    QVERIFY(QJsonDocument(inspectMv2Memory(directory.path())).toJson().contains("Resto de WAL"));
}

void Mv2PreflightTest::readsAndVerifiesCanonicalFrame() {
    const QByteArray payload = QByteArray::fromHex("00e298830a");
    unsigned char hash[BLAKE3_OUT_LEN];
    blake3_hasher hasher;
    blake3_hasher_init(&hasher);
    blake3_hasher_update(&hasher, payload.constData(), size_t(payload.size()));
    blake3_hasher_finalize(&hasher, hash, sizeof(hash));

    QByteArray toc(16, '\0'); // TOC version and empty segment table
    const auto u64 = [&](quint64 value) {
        char bytes[8];
        qToLittleEndian(value, bytes);
        toc.append(bytes, sizeof(bytes));
    };
    u64(1); // frame count
    u64(0); // id
    u64(123); // timestamp
    toc.append(4, '\0'); // absent anchor, source, kind and track
    u64(0); // payload offset in the test file
    u64(quint64(payload.size()));
    toc.append(reinterpret_cast<const char *>(hash), sizeof(hash));
    toc.append(2 + 4 + 3, '\0'); // URI/title, plain encoding, optional length/metadata/search
    toc.append(4 * 8, '\0'); // tags, labels, extra metadata, content dates
    toc.append(1 + 4 + 3 + 4 + 4 + 4, '\0'); // chunking, role, status, lineage and enrichment

    QTemporaryFile file;
    QVERIFY(file.open());
    QCOMPARE(file.write(payload + toc), payload.size() + toc.size());
    QVERIFY(file.flush());
    QJsonArray frames;
    qint64 count = 0;
    QCOMPARE(readMv2Frames(file, payload.size(), toc.size(), 0, &count, &frames), QString());
    QCOMPARE(frames.size(), 1);
    QCOMPARE(QByteArray::fromBase64(frames.first().toObject().value("contenido_base64").toString().toLatin1()), payload);

    QVERIFY(file.seek(0));
    QCOMPARE(file.write("x", 1), 1);
    QVERIFY(file.flush());
    count = 0;
    frames = {};
    QVERIFY(readMv2Frames(file, payload.size(), toc.size(), 0, &count, &frames).contains("BLAKE3 del frame"));
    QVERIFY(frames.isEmpty());
}

void Mv2PreflightTest::recreatesCommittedMemoryWithoutReplacement() {
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    const QByteArray binary = QByteArray::fromHex("00e298830a");
    const auto base64 = QString::fromLatin1(binary.toBase64());
    const QJsonObject frame{{"timestamp", 123}, {"uri", "mv2://test/1"}, {"titulo", "Prueba"},
                            {"etiquetas", QJsonArray{"test"}}, {"contenido_base64", base64}};
    const QJsonArray segments{QJsonObject{{"segmento", "core"}, {"frames", QJsonArray{}}},
        QJsonObject{{"segmento", "conversation_segments/test.mv2"}, {"frames", QJsonArray{frame}}}};
    const QByteArray deletions = "\"documentos/privado\"\n";
    const QJsonObject sidecars{{"knowledge_tombstones.jsonl", QString::fromLatin1(deletions.toBase64())}};
    const QJsonObject data{{"ok", true}, {"segmentos", segments}, {"archivos_indice", sidecars}};
    const auto root = directory.filePath("memory");
    QCOMPARE(recreateMv2Memory(root, data), QString());
    const auto output = inspectMv2Memory(root, true);
    QVERIFY2(output.value("ok").toBool(), qPrintable(QString::fromUtf8(QJsonDocument(output).toJson())));
    QCOMPARE(output.value("sha256_verificados").toInt(), 1);
    QCOMPARE(output.value("archivos_indice").toObject(), sidecars);
    const auto restored = output.value("segmentos").toArray().last().toObject().value("frames").toArray();
    QCOMPARE(restored.size(), 1);
    const auto saved = restored.first().toObject();
    for (auto i = frame.constBegin(); i != frame.constEnd(); ++i) QCOMPARE(saved.value(i.key()), i.value());

    QVERIFY(!recreateMv2Memory(root, data).isEmpty());
    auto archive = frame;
    archive.insert("contenido_base64", "no-base64");
    const auto existing = QDir(root).filePath("conversations/test.mv2");
    QVERIFY(!writeMv2Segment(existing, QJsonArray{frame}).isEmpty());
    QVERIFY(!writeMv2Segment(directory.filePath("invalid.mv2"), QJsonArray{archive}).isEmpty());
    QVERIFY(!QFileInfo::exists(directory.filePath("invalid.mv2")));
    QCOMPARE(inspectMv2Memory(root, true), output);

    auto invalid = data;
    auto unsafe = segments;
    unsafe.replace(1, QJsonObject{{"segmento", "conversation_segments/../escape.mv2"}, {"frames", QJsonArray{frame}}});
    invalid.insert("segmentos", unsafe);
    const auto unsafeTarget = directory.filePath("unsafe");
    QVERIFY(!recreateMv2Memory(unsafeTarget, invalid).isEmpty());
    QVERIFY(!QFileInfo::exists(unsafeTarget));
}

void Mv2PreflightTest::refusesExportIntoReadOnlyDirectory() {
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    const auto readOnly = directory.filePath("readonly");
    QVERIFY(QDir().mkdir(readOnly));
    QVERIFY(QFile::setPermissions(readOnly, QFileDevice::ReadOwner |
                                               QFileDevice::ExeOwner));
    const QJsonObject frame{{"timestamp", 1}, {"contenido_base64",
                                                QString::fromLatin1(QByteArray("\0x", 2).toBase64())}};
    const QJsonObject data{{"ok", true},
                           {"segmentos", QJsonArray{
                               QJsonObject{{"segmento", "core"}, {"frames", QJsonArray{}}},
                               QJsonObject{{"segmento", "conversation_segments/test.mv2"},
                                           {"frames", QJsonArray{frame}}}}}};
    const auto target = QDir(readOnly).filePath("memory");
    const auto error = recreateMv2Memory(target, data);
    QVERIFY(!error.isEmpty());
    QVERIFY(!QFileInfo::exists(target));
    QVERIFY(QFile::setPermissions(readOnly, QFileDevice::ReadOwner |
                                               QFileDevice::WriteOwner |
                                               QFileDevice::ExeOwner));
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
