#include "mv2_preflight.h"
#include <blake3.h>

#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QRegularExpression>
#include <QSet>
#include <QtEndian>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {
constexpr qint64 headerSize = 4096;
constexpr qint64 footerSize = 56;
constexpr qint64 maxSegment = 1024ll * 1024 * 1024;
constexpr qint64 maxTotal = 2ll * 1024 * 1024 * 1024;
constexpr int maxSegments = 10000;

struct Fd {
    int value;
    explicit Fd(int fd) : value(fd) {}
    ~Fd() { if (value >= 0) ::close(value); }
    Fd(const Fd &) = delete;
    Fd &operator=(const Fd &) = delete;
};
bool unchanged(const struct stat &a, const struct stat &b) {
    return a.st_dev == b.st_dev && a.st_ino == b.st_ino && a.st_size == b.st_size &&
           a.st_mtim.tv_sec == b.st_mtim.tv_sec && a.st_mtim.tv_nsec == b.st_mtim.tv_nsec;
}
bool safeName(const QString &name) {
    return !name.isEmpty() && name != "." && name != ".." && name.size() <= 255 &&
           !name.contains('/') && !name.contains('\\') && !name.contains(QChar('\0')) && name.endsWith(".mv2");
}
QString scanSegment(int parent, const QString &name, const QString &expectedHash, qint64 expectedSize,
                    qint64 *scannedBytes, bool *hashVerified) {
    if (!safeName(name)) return "Nombre de segmento inválido.";
    const auto encoded = QFile::encodeName(name);
    Fd fd(::openat(parent, encoded.constData(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
    if (fd.value < 0) return "No se pudo abrir el segmento sin seguir enlaces.";
    struct stat before {}, after {};
    if (::fstat(fd.value, &before) != 0 || !S_ISREG(before.st_mode) || before.st_size < headerSize + footerSize || before.st_size > maxSegment)
        return "El segmento no es un archivo normal o tiene un tamaño no admitido.";
    if (expectedSize >= 0 && before.st_size != expectedSize) return "El tamaño no coincide con el manifiesto.";
    if (before.st_size > maxTotal - *scannedBytes) return "El inventario supera el límite de lectura.";
    *scannedBytes += before.st_size;
    QFile file;
    if (!file.open(fd.value, QIODevice::ReadOnly, QFileDevice::DontCloseHandle)) return "No se pudo leer el segmento.";
    const auto header = file.read(headerSize);
    if (header.size() != headerSize || header.left(4) != QByteArray("MV2\0", 4)) return "Cabecera MV2 no válida o cifrada.";
    const auto *raw = reinterpret_cast<const uchar *>(header.constData());
    if (qFromLittleEndian<quint16>(raw + 4) != 0x0201 || raw[6] != 2 || raw[7] != 1) return "Versión MV2 no admitida.";
    const auto tocOffset = qFromLittleEndian<quint64>(raw + 8);
    const auto walOffset = qFromLittleEndian<quint64>(raw + 16);
    const auto walSize = qFromLittleEndian<quint64>(raw + 24);
    const auto length = quint64(before.st_size);
    if (walOffset < quint64(headerSize) || walSize == 0 || walOffset > length || walSize > length - walOffset ||
        tocOffset > length - footerSize || tocOffset < walOffset + walSize)
        return "Desplazamientos MV2 fuera de los límites del archivo.";
    if (!file.seek(before.st_size - footerSize)) return "No se pudo leer el pie del segmento.";
    const auto footer = file.read(footerSize);
    if (footer.size() != footerSize || footer.left(8) != "MV2FOOT!") return "No se encontró el pie de confirmación MV2.";
    const auto tocLength = qFromLittleEndian<quint64>(reinterpret_cast<const uchar *>(footer.constData()) + 8);
    if (tocLength < 24 || tocLength != length - tocOffset - footerSize) return "La longitud de la tabla MV2 no coincide con el pie.";
    if (!file.seek(qint64(tocOffset))) return "No se pudo leer la tabla MV2.";
    blake3_hasher tocHasher;
    blake3_hasher_init(&tocHasher);
    quint64 remaining = tocLength;
    while (remaining > 0) {
        const auto part = file.read(qint64(qMin<quint64>(remaining, 256 * 1024)));
        if (part.isEmpty()) return "No se pudo leer la tabla MV2 completa.";
        blake3_hasher_update(&tocHasher, part.constData(), size_t(part.size()));
        remaining -= quint64(part.size());
    }
    unsigned char tocHash[BLAKE3_OUT_LEN];
    blake3_hasher_finalize(&tocHasher, tocHash, sizeof(tocHash));
    if (QByteArray(reinterpret_cast<const char *>(tocHash), sizeof(tocHash)) != footer.mid(16, 32))
        return "El BLAKE3 de la tabla MV2 no coincide con el pie.";
    if (!expectedHash.isEmpty()) {
        if (!QRegularExpression("^[0-9a-f]{64}$").match(expectedHash).hasMatch()) return "El SHA-256 del manifiesto no es válido.";
        if (!file.seek(0)) return "No se pudo verificar el segmento.";
        QCryptographicHash digest(QCryptographicHash::Sha256);
        while (!file.atEnd()) {
            const auto part = file.read(256 * 1024);
            if (part.isEmpty() && file.error() != QFileDevice::NoError) return "Error al leer el segmento completo.";
            digest.addData(part);
        }
        if (digest.result().toHex() != expectedHash.toLatin1()) return "El SHA-256 no coincide con el manifiesto.";
        *hashVerified = true;
    }
    if (::fstat(fd.value, &after) != 0 || !unchanged(before, after)) return "El segmento cambió durante la comprobación.";
    return {};
}
}

QJsonObject inspectMv2Memory(const QString &directory) {
    QJsonArray issues;
    int checked = 0, verified = 0;
    qint64 scannedBytes = 0;
    const auto fail = [&](const QString &where, const QString &message) {
        issues.append(QJsonObject{{"segmento", where}, {"error", message}});
    };
    if (directory.contains(QChar('\0'))) return {{"ok", false}, {"error", "Ruta no válida."}};
    Fd root(::open(QFile::encodeName(directory).constData(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW));
    if (root.value < 0) return {{"ok", false}, {"error", "No se pudo abrir el directorio de memoria sin seguir enlaces."}};
    Fd manifestFd(::openat(root.value, "manifest.json", O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
    struct stat manifestBefore {}, manifestAfter {};
    if (manifestFd.value < 0 || ::fstat(manifestFd.value, &manifestBefore) != 0 || !S_ISREG(manifestBefore.st_mode) ||
        manifestBefore.st_size <= 0 || manifestBefore.st_size > 8 * 1024 * 1024)
        return {{"ok", false}, {"error", "El manifiesto no es accesible o tiene un tamaño no admitido."}};
    QFile manifest;
    if (!manifest.open(manifestFd.value, QIODevice::ReadOnly, QFileDevice::DontCloseHandle)) return {{"ok", false}, {"error", "No se puede leer el manifiesto."}};
    QJsonParseError parse;
    const auto doc = QJsonDocument::fromJson(manifest.readAll(), &parse);
    if (parse.error != QJsonParseError::NoError || !doc.isObject()) return {{"ok", false}, {"error", "El manifiesto no es JSON válido."}};
    const auto data = doc.object();
    if (data.value("version").toString() != "1.0.0" || !data.value("core_segment").isString())
        return {{"ok", false}, {"error", "Versión o estructura de manifiesto no admitida."}};
    bool coreHash = false;
    const auto coreName = data.value("core_segment").toString();
    const auto coreError = scanSegment(root.value, coreName, {}, -1, &scannedBytes, &coreHash);
    if (coreError.isEmpty()) ++checked; else fail("core", coreError);
    const struct { const char *field; const char *folder; } groups[] = {
        {"conversation_segments", "conversations"}, {"knowledge_segments", "knowledge"}, {"archived_segments", "archive"}};
    for (const auto &group : groups) {
        const auto entries = data.value(group.field);
        if (!entries.isArray()) { fail(group.field, "La lista de segmentos no es válida."); continue; }
        if (entries.toArray().isEmpty()) continue;
        Fd dir(::openat(root.value, group.folder, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW));
        if (dir.value < 0) { fail(group.field, "No se puede abrir la carpeta de segmentos."); continue; }
        QSet<QString> seen;
        for (const auto &value : entries.toArray()) {
            if (checked + issues.size() >= maxSegments) { fail(group.field, "El manifiesto supera el límite de segmentos."); break; }
            const auto item = value.toObject();
            const auto name = item.value("filename").toString();
            const auto hash = item.value("checksum").toString();
            const auto size = item.value("size_bytes");
            if (!value.isObject() || !safeName(name) || !size.isDouble() || size.toDouble() < 0 || size.toDouble() > maxSegment ||
                double(qint64(size.toDouble())) != size.toDouble() || !item.value("checksum").isString() ||
                !QRegularExpression("^[0-9a-f]{64}$").match(hash).hasMatch() || seen.contains(name)) {
                fail(group.field, "Entrada de segmento inválida o duplicada."); continue;
            }
            seen.insert(name);
            bool hashVerified = false;
            const auto result = scanSegment(dir.value, name, hash, qint64(size.toDouble()), &scannedBytes, &hashVerified);
            if (result.isEmpty()) { ++checked; if (hashVerified) ++verified; }
            else fail(QString::fromLatin1(group.field) + "/" + name, result);
        }
    }
    if (::fstat(manifestFd.value, &manifestAfter) != 0 || !unchanged(manifestBefore, manifestAfter))
        fail("manifest.json", "El manifiesto cambió durante la comprobación.");
    return {{"ok", issues.isEmpty()}, {"segmentos_comprobados", checked}, {"sha256_verificados", verified},
            {"bytes_comprobados", double(scannedBytes)}, {"errores", issues},
            {"alcance", "Cabecera, límites, BLAKE3 del pie y SHA-256 del manifiesto; no decodifica frames ni interpreta WAL."}};
}
