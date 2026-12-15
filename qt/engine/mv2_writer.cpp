#include "mv2_writer.h"

#include <QCryptographicHash>
#include <QDateTime>
#include <QDir>
#include <QFileInfo>
#include <QJsonDocument>
#include <QJsonObject>
#include <QMap>
#include <QSet>
#include <QTemporaryDir>
#include <QTemporaryFile>
#include <QtEndian>
#include <blake3.h>
#include <fcntl.h>
#include <linux/fs.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace {
constexpr quint64 headerSize = 4096;
constexpr quint64 walSize = 64 * 1024;
constexpr qsizetype maxFrameBytes = 16 * 1024 * 1024;
constexpr qsizetype capacity = 50 * 1024 * 1024;

class Encoder {
public:
    QByteArray data;

    template<class Integer> void integer(Integer value) {
        char bytes[sizeof(Integer)];
        qToLittleEndian(value, bytes);
        data.append(bytes, sizeof(bytes));
    }

    void zeros(qsizetype count) { data.append(QByteArray(count, '\0')); }

    void text(const QString &value) {
        const auto bytes = value.toUtf8();
        integer(quint64(bytes.size()));
        data.append(bytes);
    }

    void optionalText(const QString &value) {
        integer(quint8(!value.isEmpty()));
        if (!value.isEmpty()) text(value);
    }
};

QByteArray digest(QByteArrayView bytes) {
    blake3_hasher hasher;
    blake3_hasher_init(&hasher);
    blake3_hasher_update(&hasher, bytes.constData(), size_t(bytes.size()));
    unsigned char hash[BLAKE3_OUT_LEN];
    blake3_hasher_finalize(&hasher, hash, sizeof(hash));
    return QByteArray(reinterpret_cast<const char *>(hash), sizeof(hash));
}

bool syncDirectory(const QString &path) {
    const int fd = ::open(QFile::encodeName(path).constData(), O_DIRECTORY | O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    const bool success = ::fsync(fd) == 0;
    ::close(fd);
    return success;
}

void appendTocDefaults(Encoder &toc) {
    // Canonical memvid-core 2.0.140 TOC for a committed segment without indexes.
    toc.zeros(1);                    // lex
    toc.integer(quint64(0));          // lex segments
    toc.zeros(2);                    // vec, clip
    toc.zeros(5);                    // time, temporal, memories, logic mesh, sketch
    toc.integer(quint64(0));          // segment catalog next id
    toc.integer(quint32(1));          // segment catalog version
    toc.zeros(1);                    // lex enabled
    for (int i = 0; i < 6; ++i) toc.integer(quint64(0)); // segment catalog vectors
    toc.text("free-tier");
    toc.integer(qint64(1));          // ticket sequence
    toc.integer(quint64(0));          // expires
    toc.integer(quint64(capacity));
    toc.zeros(1);                    // ticket unverified
    toc.zeros(2);                    // memory binding and replay manifest
    toc.zeros(16);                   // enrichment queue count and timestamp
    toc.zeros(32);                   // Merkle root
    toc.zeros(32);                   // TOC checksum, zero during hashing
    const auto checksum = digest(toc.data);
    toc.data.replace(toc.data.size() - checksum.size(), checksum.size(), checksum);
}

QString appendFrame(Encoder &toc, QFile &file, const QJsonObject &frame, quint64 index) {
    const auto encoded = frame.value("contenido_base64");
    const auto tags = frame.value("etiquetas").toArray();
    const auto uri = frame.value("uri").toString();
    const auto title = frame.value("titulo").toString();
    if (!encoded.isString() || encoded.toString().size() > (maxFrameBytes + 2) / 3 * 4 ||
        !frame.value("timestamp").isDouble() ||
        tags.size() > 1024 || uri.size() > 65536 || title.size() > 65536)
        return "Metadatos o contenido de frame no válidos.";
    const auto raw = QByteArray::fromBase64Encoding(encoded.toString().toLatin1(), QByteArray::AbortOnBase64DecodingErrors);
    if (!raw || QString::fromLatin1(raw.decoded.toBase64()) != encoded.toString() ||
        raw.decoded.size() > maxFrameBytes || raw.decoded.size() > capacity - file.pos())
        return "Contenido base64 no válido o capacidad MV2 excedida.";
    const auto offset = file.pos();
    if (file.write(raw.decoded) != raw.decoded.size()) return file.errorString();

    toc.integer(index);
    toc.integer(frame.value("timestamp").toInteger());
    toc.zeros(4);                    // anchor, anchor source, kind, track
    toc.integer(quint64(offset));
    toc.integer(quint64(raw.decoded.size()));
    toc.data.append(digest(raw.decoded));
    toc.optionalText(uri.isEmpty() ? QString("mv2://frame/%1").arg(index) : uri);
    toc.optionalText(title);
    toc.integer(quint32(0));          // plain canonical bytes
    toc.integer(quint8(1));           // canonical length Some(...)
    toc.integer(quint64(raw.decoded.size()));
    toc.zeros(2);                    // metadata and search text
    toc.integer(quint64(tags.size()));
    for (const auto &tag : tags) {
        if (!tag.isString() || tag.toString().size() > 4096) return "Etiqueta MV2 no válida.";
        toc.text(tag.toString());
    }
    toc.zeros(24);                   // labels, extra metadata, content dates
    toc.zeros(1);                    // chunk manifest
    toc.integer(quint32(0));          // role: document
    toc.zeros(3);                    // parent id, chunk index and chunk count
    toc.integer(quint32(0));          // status: active
    toc.zeros(4);                    // supersedes, superseded_by, source hash and path
    toc.integer(quint32(0));          // enrichment state
    return {};
}
}

QString writeMv2Segment(const QString &path, const QJsonArray &frames) {
    if (!path.endsWith(".mv2") || path.contains(QChar('\0')) || frames.size() > 10000)
        return "Ruta de salida o número de frames MV2 no válido.";
    const auto target = QFileInfo(path).absoluteFilePath();
    QTemporaryFile file(QFileInfo(target).dir().filePath(".genesys-da-mv2-XXXXXX"));
    if (!file.open() || !file.resize(qint64(headerSize + walSize)) || !file.seek(qint64(headerSize + walSize)))
        return file.errorString();
    Encoder toc;
    toc.integer(quint64(0));          // TOC version
    toc.integer(quint64(0));          // SegmentMeta entries
    toc.integer(quint64(frames.size()));
    quint64 index = 0;
    for (const auto &frame : frames) {
        const auto error = appendFrame(toc, file, frame.toObject(), index++);
        if (!error.isEmpty()) return error;
        if (toc.data.size() > maxFrameBytes - 512) return "Tabla MV2 demasiado grande.";
    }
    appendTocDefaults(toc);
    const auto tocOffset = file.pos();
    Encoder footer;
    footer.data.append("MV2FOOT!");
    footer.integer(quint64(toc.data.size()));
    footer.data.append(digest(toc.data));
    footer.integer(quint64(1));      // first committed generation
    if (tocOffset + toc.data.size() + footer.data.size() > capacity)
        return "Capacidad MV2 excedida.";
    Encoder header;
    header.data.append("MV2\0", 4);
    header.integer(quint16(0x0201));
    header.integer(quint8(2));
    header.integer(quint8(1));
    header.integer(quint64(tocOffset));
    header.integer(headerSize);
    header.integer(walSize);
    header.zeros(16);                // checkpoint byte position and sequence for empty WAL
    header.data.append(toc.data.right(32));
    if (file.write(toc.data) != toc.data.size() || file.write(footer.data) != footer.data.size() ||
        !file.seek(0) || file.write(header.data) != header.data.size() || !file.flush())
        return file.errorString();
    if (::fsync(file.handle()) != 0) return "No se pudo sincronizar el segmento MV2.";
    // The target only becomes visible once complete, and link refuses to overwrite it.
    if (::link(QFile::encodeName(file.fileName()).constData(), QFile::encodeName(target).constData()) != 0)
        return "No se pudo publicar el nuevo segmento MV2. Comprueba el destino y los permisos.";
    if (!syncDirectory(QFileInfo(target).absolutePath()))
        return "Segmento publicado, pero no se pudo sincronizar su directorio.";
    return {};
}

QString recreateMv2Memory(const QString &path, const QJsonObject &exported) {
    if (path.isEmpty() || path.contains(QChar('\0')) || !exported.value("ok").toBool() ||
        !exported.value("segmentos").isArray())
        return "Se esperaba un directorio nuevo y una exportación MV2 completa.";
    const auto segments = exported.value("segmentos").toArray();
    if (segments.isEmpty() || segments.size() > 10000) return "Número de segmentos no válido.";
    const QFileInfo target(QDir::cleanPath(path));
    const auto parent = target.absolutePath();
    if (target.exists() || target.isSymLink() || target.fileName().isEmpty())
        return "El directorio de destino ya existe.";
    QTemporaryDir stage(QDir(parent).filePath(".genesys-da-memory-XXXXXX"));
    if (!stage.isValid()) return stage.errorString();
    const QDir root(stage.path());
    const QMap<QString, QString> groups{{"conversation_segments", "conversations"},
                                       {"knowledge_segments", "knowledge"},
                                       {"archived_segments", "archive"}};
    const auto now = QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs);
    QJsonObject manifest{{"version", "1.0.0"}, {"created_at", now}, {"updated_at", now},
                         {"core_segment", "core.mv2"}};
    QMap<QString, QJsonArray> entries;
    for (auto group = groups.cbegin(); group != groups.cend(); ++group) {
        if (!root.mkdir(group.value())) return "No se pudo crear la estructura de memoria.";
        entries.insert(group.key(), {});
    }
    QSet<QString> seen;
    for (const auto &value : segments) {
        const auto segment = value.toObject();
        const auto label = segment.value("segmento").toString();
        if (!segment.value("frames").isArray() || seen.contains(label))
            return "La exportación contiene segmentos inválidos o duplicados.";
        seen.insert(label);
        const auto frames = segment.value("frames").toArray();
        if (label == "core") {
            const auto error = writeMv2Segment(root.filePath("core.mv2"), frames);
            if (!error.isEmpty()) return error;
            continue;
        }
        const auto parts = label.split('/');
        const auto folder = groups.value(parts.value(0));
        const auto name = parts.value(1);
        if (parts.size() != 2 || folder.isEmpty() || !name.endsWith(".mv2") ||
            name.contains('\\') || name.contains(QChar('\0')))
            return "Nombre de segmento exportado no válido.";
        const auto filePath = root.filePath(folder + "/" + name);
        const auto error = writeMv2Segment(filePath, frames);
        if (!error.isEmpty()) return error;

        // The manifest requires summary values even when the frame is external binary data.
        qint64 messages = 0, tokens = 0;
        QString id = name;
        QString model = "Genesys Desktop Agent";
        QString createdAt = now;
        bool first = true;
        for (const auto &item : frames) {
            const auto record = item.toObject();
            const auto payload = QByteArray::fromBase64(record.value("contenido_base64").toString().toLatin1());
            const auto object = QJsonDocument::fromJson(payload).object();
            messages += object.value("messages").toArray().size();
            tokens += qBound(qint64(0), object.value("tokens_used").toInteger(), qint64(UINT32_MAX));
            if (first) {
                first = false;
                id = object.value("id").toString(id);
                model = object.value("model_used").toString(model);
                const auto date = QDateTime::fromString(object.value("timestamp").toString(), Qt::ISODate);
                if (date.isValid() && date.timeSpec() != Qt::LocalTime)
                    createdAt = date.toUTC().toString(Qt::ISODateWithMs);
            }
        }
        QFile file(filePath);
        QCryptographicHash sha(QCryptographicHash::Sha256);
        if (!file.open(QIODevice::ReadOnly) || !sha.addData(&file))
            return "No se pudo calcular el SHA-256 del segmento recreado.";
        entries[parts[0]].append(QJsonObject{{"id", id}, {"filename", name}, {"created_at", createdAt},
            {"size_bytes", file.size()}, {"message_count", qMin(messages, qint64(UINT32_MAX))},
            {"model_used", model}, {"tokens_used", qMin(tokens, qint64(UINT32_MAX))},
            {"checksum", QString::fromLatin1(sha.result().toHex())}});
    }
    if (!seen.contains("core")) return "La exportación no contiene el segmento principal.";
    const auto files = exported.value("archivos_indice");
    if (!files.isUndefined() && !files.isObject()) return "Archivos auxiliares MV2 no válidos.";
    const auto sidecars = files.toObject();
    for (auto i = sidecars.constBegin(); i != sidecars.constEnd(); ++i) {
        if ((i.key() != "knowledge_index.jsonl" && i.key() != "knowledge_tombstones.jsonl") ||
            !i.value().isString() || i.value().toString().size() > (maxFrameBytes + 2) / 3 * 4)
            return "Archivo auxiliar MV2 no válido.";
        const auto data = QByteArray::fromBase64Encoding(i.value().toString().toLatin1(), QByteArray::AbortOnBase64DecodingErrors);
        if (!data || data.decoded.size() > maxFrameBytes || QString::fromLatin1(data.decoded.toBase64()) != i.value().toString())
            return "Contenido base64 auxiliar MV2 no válido.";
        QFile file(root.filePath(i.key()));
        if (!file.open(QIODevice::WriteOnly | QIODevice::NewOnly) || file.write(data.decoded) != data.decoded.size() ||
            !file.flush() || ::fsync(file.handle()) != 0)
            return "No se pudo grabar un archivo auxiliar MV2.";
    }
    for (auto i = entries.cbegin(); i != entries.cend(); ++i) manifest.insert(i.key(), i.value());
    QFile manifestFile(root.filePath("manifest.json"));
    const auto json = QJsonDocument(manifest).toJson();
    if (!manifestFile.open(QIODevice::WriteOnly | QIODevice::NewOnly) ||
        manifestFile.write(json) != json.size() || !manifestFile.flush() || ::fsync(manifestFile.handle()) != 0)
        return "No se pudo grabar el manifiesto MV2.";
    manifestFile.close();
    if (!syncDirectory(stage.path())) return "No se pudo sincronizar la memoria preparada.";
    const auto destination = QFile::encodeName(target.absoluteFilePath());
    if (::syscall(SYS_renameat2, AT_FDCWD, QFile::encodeName(stage.path()).constData(),
                  AT_FDCWD, destination.constData(), RENAME_NOREPLACE) != 0)
        return "No se pudo publicar la memoria MV2 en el directorio nuevo.";
    stage.setAutoRemove(false);
    if (!syncDirectory(parent)) return "Memoria publicada, pero no se pudo sincronizar su directorio padre.";
    return {};
}
