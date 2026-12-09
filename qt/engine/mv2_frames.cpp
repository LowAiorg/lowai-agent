#include "mv2_frames.h"

#include <QJsonObject>
#include <QtEndian>
#include <blake3.h>
#include <zstd.h>

#include <stdexcept>

namespace {
constexpr quint64 fieldLimit = 16 * 1024 * 1024;
constexpr qint64 exportLimit = 64 * 1024 * 1024;

// Fixed-width little-endian bincode, as used in memvid-core's canonical TOC.
class TocReader {
public:
    explicit TocReader(QByteArray data) : data_(std::move(data)) {}

    template<class Integer> Integer integer() {
        return qFromLittleEndian<Integer>(bytes(sizeof(Integer)).constData());
    }
    QByteArrayView bytes(quint64 count) {
        if (count > quint64(data_.size() - position_)) throw std::runtime_error("Tabla MV2 truncada.");
        const QByteArrayView view(data_.constData() + position_, qsizetype(count));
        position_ += qsizetype(count);
        return view;
    }
    QString text() {
        const auto count = integer<quint64>();
        if (count > fieldLimit) throw std::runtime_error("Campo de texto MV2 demasiado grande.");
        return QString::fromUtf8(bytes(count));
    }
    template<class Read> void optional(Read read) {
        const auto tag = integer<quint8>();
        if (tag > 1) throw std::runtime_error("Campo opcional MV2 no válido.");
        if (tag) read();
    }
    template<class Read> void sequence(quint64 limit, Read read) {
        const auto count = integer<quint64>();
        if (count > limit) throw std::runtime_error("Colección MV2 demasiado grande.");
        for (quint64 i = 0; i < count; ++i) read(i);
    }

private:
    QByteArray data_;
    qsizetype position_ = 0;
};

void skipDocumentMetadata(TocReader &reader) {
    const auto text = [&] { reader.text(); };
    reader.optional(text);                                  // mime
    reader.optional([&] { reader.bytes(8); });               // bytes
    reader.optional(text);                                  // hash
    for (int i = 0; i < 2; ++i) reader.optional([&] { reader.bytes(4); }); // dimensions
    reader.optional([] { throw std::runtime_error("Metadatos de color MV2 aún no admitidos."); });
    reader.optional(text);                                  // caption
    for (int i = 0; i < 3; ++i) {
        reader.optional([] { throw std::runtime_error("Metadatos multimedia MV2 aún no admitidos."); });
    }
}
}

QString readMv2Frames(QFile &file, quint64 tocOffset, quint64 tocLength, quint64 payloadStart,
                      qint64 *exportedBytes, QJsonArray *frames) {
    if (tocLength > fieldLimit || tocLength > quint64(exportLimit - *exportedBytes) ||
        !file.seek(qint64(tocOffset))) return "Tabla MV2 demasiado grande o inaccesible.";
    *exportedBytes += qint64(tocLength);
    auto toc = file.read(qint64(tocLength));
    if (quint64(toc.size()) != tocLength) return "Lectura incompleta de la tabla MV2.";
    TocReader reader(std::move(toc));
    try {
        if (reader.integer<quint64>() != 0) return "Versión de tabla MV2 no admitida.";
        reader.sequence(10000, [&](quint64) { reader.bytes(76); }); // SegmentMeta
        reader.sequence(100000, [&](quint64 index) {
            const auto id = reader.integer<quint64>();
            if (id != index) throw std::runtime_error("Identificador de frame MV2 no válido.");
            const auto timestamp = reader.integer<qint64>();
            const auto text = [&] { reader.text(); };
            const auto word = [&] { reader.bytes(4); };
            const auto longWord = [&] { reader.bytes(8); };
            reader.optional(longWord); // anchor
            reader.optional(word);
            reader.optional(text);     // kind
            reader.optional(text);     // track
            const auto offset = reader.integer<quint64>();
            const auto size = reader.integer<quint64>();
            const auto expectedHash = reader.bytes(BLAKE3_OUT_LEN);
            QString uri, title;
            reader.optional([&] { uri = reader.text(); });
            reader.optional([&] { title = reader.text(); });
            const auto encoding = reader.integer<quint32>();
            quint64 originalSize = size;
            reader.optional([&] { originalSize = reader.integer<quint64>(); });
            reader.optional([&] { skipDocumentMetadata(reader); });
            reader.optional(text);     // search text
            QJsonArray tags;
            reader.sequence(1024, [&](quint64) { tags.append(reader.text()); });
            reader.sequence(1024, [&](quint64) { text(); }); // labels
            reader.sequence(4096, [&](quint64) { text(); text(); }); // metadata map
            reader.sequence(1024, [&](quint64) { text(); }); // content dates
            reader.optional([&] {
                longWord(); // chunk chars
                reader.sequence(10000, [&](quint64) { reader.bytes(16); });
            });
            word(); // role
            reader.optional(longWord); // parent
            reader.optional(word); // chunk index
            reader.optional(word); // chunk count
            const auto status = reader.integer<quint32>();
            reader.optional(longWord); // supersedes
            reader.optional(longWord); // superseded by
            reader.optional([&] { reader.bytes(32); }); // source SHA-256
            reader.optional(text); // source path
            word(); // enrichment
            if (status > 2 || encoding > 1) throw std::runtime_error("Estado o codificación de frame MV2 no admitidos.");
            if (status != 0) return;
            if (offset < payloadStart || offset > tocOffset || size > tocOffset - offset || size > fieldLimit ||
                originalSize > fieldLimit || qint64(originalSize) > exportLimit - *exportedBytes)
                throw std::runtime_error("El contenido de los frames MV2 supera los límites admitidos.");
            if (!file.seek(qint64(offset))) throw std::runtime_error("No se pudo acceder al frame MV2.");
            auto raw = file.read(qint64(size));
            blake3_hasher hasher;
            blake3_hasher_init(&hasher);
            blake3_hasher_update(&hasher, raw.constData(), size_t(raw.size()));
            unsigned char hash[BLAKE3_OUT_LEN];
            blake3_hasher_finalize(&hasher, hash, sizeof(hash));
            if (quint64(raw.size()) != size ||
                QByteArrayView(reinterpret_cast<const char *>(hash), sizeof(hash)) != expectedHash)
                throw std::runtime_error("El BLAKE3 del frame MV2 no coincide.");
            if (encoding == 1) {
                QByteArray decoded(qsizetype(originalSize), Qt::Uninitialized);
                const size_t result = ZSTD_decompress(decoded.data(), size_t(decoded.size()), raw.constData(), size_t(raw.size()));
                if (ZSTD_isError(result) || result != size_t(decoded.size()))
                    throw std::runtime_error("No se pudo descomprimir el frame MV2.");
                raw = std::move(decoded);
            } else if (originalSize != size) {
                throw std::runtime_error("La longitud canónica del frame MV2 no coincide.");
            }
            *exportedBytes += raw.size();
            frames->append(QJsonObject{{"id", qint64(id)}, {"timestamp", timestamp}, {"uri", uri}, {"titulo", title},
                                       {"etiquetas", tags}, {"contenido_base64", QString::fromLatin1(raw.toBase64())}});
        });
    } catch (const std::exception &error) {
        return QString::fromUtf8(error.what());
    }
    return {};
}
