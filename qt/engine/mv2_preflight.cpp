#include "mv2_preflight.h"
#include "mv2_frames.h"
#include <blake3.h>

#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QRegularExpression>
#include <QSet>
#include <QtEndian>
#include <cerrno>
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
QByteArray blake3Region(QFile &file, quint64 length) {
    blake3_hasher hasher;
    blake3_hasher_init(&hasher);
    while (length > 0) {
        const auto part = file.read(qint64(qMin<quint64>(length, 256 * 1024)));
        if (part.isEmpty()) return {};
        blake3_hasher_update(&hasher, part.constData(), size_t(part.size()));
        length -= quint64(part.size());
    }
    unsigned char hash[BLAKE3_OUT_LEN];
    blake3_hasher_finalize(&hasher, hash, sizeof(hash));
    return QByteArray(reinterpret_cast<const char *>(hash), sizeof(hash));
}

// On-disk record layout of memvid-core (src/io/wal.rs). The sequence
// in the file header is the committed sequence; checkpoint_pos is a byte offset.
QString scanWal(QFile &file, quint64 offset, quint64 size, quint64 checkpointSequence, int *pending) {
    constexpr quint64 recordHeaderSize = 48;
    const auto restIsZero = [&](quint64 cursor) {
        if (!file.seek(qint64(offset + cursor))) return false;
        quint64 remaining = size - cursor;
        while (remaining > 0) {
            const auto part = file.read(qint64(qMin<quint64>(remaining, 4096)));
            if (part.isEmpty()) return false;
            for (const char byte : part)
                if (byte != 0) return false;
            remaining -= quint64(part.size());
        }
        return true;
    };
    quint64 cursor = 0;
    for (; size - cursor >= recordHeaderSize;) {
        if (!file.seek(qint64(offset + cursor))) return "No se pudo acceder al WAL.";
        const auto header = file.read(recordHeaderSize);
        if (header.size() != recordHeaderSize) return "Cabecera de registro WAL incompleta.";
        const auto *raw = reinterpret_cast<const uchar *>(header.constData());
        const auto sequence = qFromLittleEndian<quint64>(raw);
        const auto length = qFromLittleEndian<quint32>(raw + 8);
        if (sequence == 0 && length == 0)
            return restIsZero(cursor) ? QString()
                                      : QString("El WAL contiene datos tras el terminador.");
        if (sequence == 0 || length == 0 || length > size - cursor - recordHeaderSize)
            return "Registro WAL con secuencia o longitud fuera de rango.";
        if (blake3Region(file, length) != header.mid(16, 32))
            return "El BLAKE3 del registro WAL no coincide.";
        if (sequence > checkpointSequence) ++*pending;
        cursor += recordHeaderSize + length;
    }
    if (!restIsZero(cursor)) return "Resto de WAL incompleto o no válido.";
    return {};
}
// The inspected memvid-core variants encode the checksum as the last 32
// bytes. Verify the canonical encoding with that field zeroed.
bool verifiesTocChecksum(QFile &file, quint64 offset, quint64 length, const QByteArray &expected) {
    constexpr quint64 digestSize = BLAKE3_OUT_LEN;
    if (length < digestSize || !file.seek(qint64(offset))) return false;
    blake3_hasher hasher;
    blake3_hasher_init(&hasher);
    quint64 remaining = length - digestSize;
    while (remaining > 0) {
        const auto part = file.read(qint64(qMin<quint64>(remaining, 256 * 1024)));
        if (part.isEmpty()) return false;
        blake3_hasher_update(&hasher, part.constData(), size_t(part.size()));
        remaining -= quint64(part.size());
    }
    const auto stored = file.read(digestSize);
    if (stored != expected) return false;
    const unsigned char zeros[digestSize] = {};
    blake3_hasher_update(&hasher, zeros, digestSize);
    unsigned char hash[digestSize];
    blake3_hasher_finalize(&hasher, hash, digestSize);
    return stored == QByteArray(reinterpret_cast<const char *>(hash), digestSize);
}
QString scanSegment(int parent, const QString &name, const QString &expectedHash, qint64 expectedSize,
                    qint64 *scannedBytes, bool *hashVerified, int *pending, qint64 *exportedBytes, QJsonArray *frames) {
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
    if (blake3Region(file, tocLength) != footer.mid(16, 32))
        return "El BLAKE3 de la tabla MV2 no coincide con el pie.";
    if (!verifiesTocChecksum(file, tocOffset, tocLength, header.mid(48, BLAKE3_OUT_LEN)))
        return "El BLAKE3 interno de la tabla MV2 no coincide con su contenido o su cabecera.";
    if (qFromLittleEndian<quint64>(raw + 32) >= walSize)
        return "El punto de control WAL queda fuera de su región.";
    const auto walError = scanWal(file, walOffset, walSize, qFromLittleEndian<quint64>(raw + 40), pending);
    if (!walError.isEmpty()) return walError;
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
    if (frames && *pending > 0) return "El segmento tiene cambios pendientes en el WAL.";
    if (frames) {
        const auto error = readMv2Frames(file, tocOffset, tocLength, walOffset + walSize, exportedBytes, frames);
        if (!error.isEmpty()) return error;
    }
    if (::fstat(fd.value, &after) != 0 || !unchanged(before, after)) return "El segmento cambió durante la comprobación.";
    return {};
}
}

QJsonObject inspectMv2Memory(const QString &directory, bool exportFrames) {
    QJsonArray issues;
    int checked = 0, verified = 0, walRecordsPending = 0;
    QJsonArray pendingSegments, exported;
    qint64 exportedBytes = 0;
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
    const auto inspect = [&](int parent, const QString &name, const QString &label, const QString &hash,
                             qint64 size, bool *hashVerified) {
        int pending = 0;
        QJsonArray frames;
        const auto error = scanSegment(parent, name, hash, size, &scannedBytes, hashVerified, &pending,
                                       &exportedBytes, exportFrames ? &frames : nullptr);
        if (!error.isEmpty()) {
            fail(label, error);
            return;
        }
        ++checked;
        if (exportFrames) exported.append(QJsonObject{{"segmento", label}, {"frames", frames}});
        if (*hashVerified) ++verified;
        if (pending > 0) {
            walRecordsPending += pending;
            pendingSegments.append(QJsonObject{{"segmento", label}, {"registros_pendientes", pending}});
        }
    };
    inspect(root.value, coreName, "core", {}, -1, &coreHash);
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
            inspect(dir.value, name, QString::fromLatin1(group.field) + "/" + name, hash, size.toInteger(), &hashVerified);
        }
    }
    QJsonObject sidecars;
    if (exportFrames && issues.isEmpty()) {
        for (const auto *name : {"knowledge_index.jsonl", "knowledge_tombstones.jsonl"}) {
            Fd fd(::openat(root.value, name, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
            if (fd.value < 0 && errno == ENOENT) continue;
            struct stat before {}, after {};
            if (fd.value < 0 || ::fstat(fd.value, &before) != 0 || !S_ISREG(before.st_mode) ||
                before.st_size < 0 || before.st_size > 16 * 1024 * 1024 ||
                before.st_size > 64 * 1024 * 1024 - exportedBytes) {
                fail(name, "Archivo auxiliar MV2 no accesible o demasiado grande.");
                continue;
            }
            QFile file;
            if (!file.open(fd.value, QIODevice::ReadOnly, QFileDevice::DontCloseHandle)) {
                fail(name, "No se pudo leer el archivo auxiliar MV2.");
                continue;
            }
            const auto bytes = file.read(before.st_size + 1);
            if (bytes.size() != before.st_size || ::fstat(fd.value, &after) != 0 || !unchanged(before, after)) {
                fail(name, "El archivo auxiliar MV2 cambió durante la lectura.");
                continue;
            }
            exportedBytes += bytes.size();
            sidecars.insert(QString::fromLatin1(name), QString::fromLatin1(bytes.toBase64()));
        }
    }
    if (::fstat(manifestFd.value, &manifestAfter) != 0 || !unchanged(manifestBefore, manifestAfter))
        fail("manifest.json", "El manifiesto cambió durante la comprobación.");
    QJsonObject report{{"ok", issues.isEmpty()}, {"segmentos_comprobados", checked}, {"sha256_verificados", verified},
            {"bytes_comprobados", scannedBytes}, {"errores", issues},
            {"wal_registros_pendientes", walRecordsPending}, {"wal_segmentos_pendientes", pendingSegments},
            {"alcance", "Verifica cabecera, tabla, WAL y SHA-256 del manifiesto sin modificar el origen."}};
    if (exportFrames && issues.isEmpty()) {
        report.insert("segmentos", exported);
        if (!sidecars.isEmpty()) report.insert("archivos_indice", sidecars);
    }
    return report;
}
