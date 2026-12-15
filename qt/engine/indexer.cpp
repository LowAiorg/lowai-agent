#include "indexer.h"
#include "file_tools.h"

#include <QCryptographicHash>
#include <QDateTime>
#include <QDir>
#include <QDirIterator>
#include <QFile>
#include <QFileInfo>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLockFile>
#include <QSaveFile>
#include <QSet>
#include <QUuid>

namespace {
constexpr qint64 maxIndex = 16 * 1024 * 1024;
constexpr qint64 maxBatch = 8 * 1024 * 1024;
const QByteArray markerContent("GENESYS_CPP_INDEX_V1\n");
const QSet<QString> excluded{".git", "target", "node_modules", "vendor", "dist", "build", "venv", "__pycache__"};
const QSet<QString> extensions{"txt", "md", "rst", "py", "rs", "c", "h", "cpp", "hpp", "cc", "cxx", "js", "ts", "json", "toml", "yaml", "yml", "html", "css", "sh", "java", "go"};

IndexResult store(const QString &indexDir, const QList<QPair<QString, QString>> &documents) {
    if (indexDir.isEmpty()) return {false, "Configura GENESYS_CPP_INDEX_DIR para usar un índice separado del MVP."};
    if (!QDir().mkpath(indexDir)) return {false, "No se pudo crear el directorio del índice."};
    if (QFileInfo(indexDir).isSymLink()) return {false, "El directorio del índice no puede ser un enlace simbólico."};
    const QDir dir(indexDir);
    const auto markerPath = dir.filePath(".genesys-da-cpp-index");
    const QFileInfo markerInfo(markerPath);
    if (markerInfo.isSymLink()) return {false, "El marcador del índice no puede ser un enlace simbólico."};
    if (!markerInfo.exists() && !dir.entryList(QDir::AllEntries | QDir::Hidden | QDir::System | QDir::NoDotAndDotDot).isEmpty())
        return {false, "El directorio no está vacío y no es un índice C++ propio."};
    if (markerInfo.exists()) {
        QFile initialMarker(markerPath);
        if (!initialMarker.open(QIODevice::ReadOnly) || initialMarker.readAll() != markerContent)
            return {false, "El marcador del índice no es válido."};
    }
    if (QFileInfo(dir.filePath("knowledge_index.jsonl")).isSymLink()) return {false, "El índice no puede ser un enlace simbólico."};
    if (!QFile::setPermissions(indexDir, QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner)) return {false, "No se pudo proteger el directorio del índice."};
    QLockFile lock(dir.filePath(".genesys-da-cpp.lock"));
    lock.setStaleLockTime(0);
    if (!lock.tryLock(0)) return {false, "Otro proceso está utilizando el índice C++."};
    QFile marker(markerPath);
    const auto indexPath = dir.filePath("knowledge_index.jsonl");
    if (!marker.exists()) {
        // A pre-existing index is never adopted or overwritten.
        if (QFile::exists(indexPath) || QFile::exists(dir.filePath("knowledge_tombstones.jsonl")))
            return {false, "El directorio contiene datos anteriores y no es un índice C++ propio."};
        if (!marker.open(QIODevice::WriteOnly | QIODevice::NewOnly)) return {false, "No se pudo crear el marcador del índice."};
        if (!marker.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner) || marker.write(markerContent) != markerContent.size() || !marker.flush())
            return {false, "No se pudo guardar el marcador del índice."};
        marker.close();
    } else {
        if (!marker.open(QIODevice::ReadOnly) || marker.readAll() != markerContent) return {false, "El marcador del índice no es válido."};
    }
    QFile existing(indexPath);
    QByteArray old;
    QSet<QByteArray> known;
    if (existing.exists()) {
        if (!existing.open(QIODevice::ReadOnly) || existing.size() > maxIndex) return {false, "No se puede leer el índice o es demasiado grande."};
        old = existing.readAll();
        for (const auto &line : old.split('\n')) {
            if (line.trimmed().isEmpty()) continue;
            const auto doc = QJsonDocument::fromJson(line);
            if (!doc.isObject() || !doc.object().value("source").isString() || !doc.object().value("checksum").isString())
                return {false, "El índice existente no es válido; no se modificará."};
            const auto obj = doc.object();
            known.insert(obj.value("source").toString().toUtf8() + '\0' + obj.value("checksum").toString().toLatin1());
        }
    }
    QByteArray updated = old;
    if (!updated.isEmpty() && !updated.endsWith('\n')) updated += '\n';
    int added = 0;
    for (const auto &document : documents) {
        const auto checksum = QCryptographicHash::hash(document.second.toUtf8(), QCryptographicHash::Sha256).toHex();
        const auto key = document.first.toUtf8() + '\0' + checksum;
        if (known.contains(key)) continue;
        const QJsonObject entry{{"id", QUuid::createUuid().toString(QUuid::WithoutBraces)}, {"source", document.first},
                                {"content", document.second}, {"timestamp", QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs)},
                                {"checksum", QString::fromLatin1(checksum)}};
        const auto line = QJsonDocument(entry).toJson(QJsonDocument::Compact) + '\n';
        if (updated.size() + line.size() > maxIndex) return {false, "El índice resultante superaría el límite de 16 MiB."};
        updated += line; known.insert(key); ++added;
    }
    if (added) {
        QSaveFile output(indexPath);
        output.setDirectWriteFallback(false);
        if (!output.open(QIODevice::WriteOnly) || !output.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner) ||
            output.write(updated) != updated.size() || !output.commit()) return {false, "No se pudo guardar el índice; se conserva el anterior."};
    }
    return {true, QString("Indexación terminada: %1 fragmentos nuevos de %2 archivos leídos.").arg(added).arg(documents.size())};
}
}

IndexResult indexProject(const QString &project, const QString &indexDir) {
    const QFileInfo rootInfo(project);
    if (!rootInfo.isDir() || rootInfo.isSymLink()) return {false, "El proyecto debe ser una carpeta accesible sin enlace simbólico."};
    const QDir root(rootInfo.absoluteFilePath());
    QList<QPair<QString, QString>> documents;
    qint64 total = 0;
    QStringList pending{root.path()};
    int visited = 0;
    while (!pending.isEmpty() && documents.size() < 200 && visited < 20000 && total < maxBatch) {
        const auto current = pending.takeLast();
        QDirIterator it(current, QDir::AllEntries | QDir::NoDotAndDotDot | QDir::NoSymLinks);
        while (it.hasNext() && documents.size() < 200 && visited < 20000 && total < maxBatch) {
            it.next(); ++visited;
            const auto info = it.fileInfo();
            if (info.fileName().startsWith('.') || excluded.contains(info.fileName()) || info.isSymLink()) continue;
            if (info.isDir()) { pending.append(info.absoluteFilePath()); continue; }
            if (!info.isFile() || !extensions.contains(info.suffix().toLower())) continue;
            const auto relative = root.relativeFilePath(info.absoluteFilePath());
            const auto result = FileTools::readFile(root.path(), relative);
            if (!result.ok) continue;
            const auto size = result.text.toUtf8().size();
            if (total + size > maxBatch) { total = maxBatch; break; }
            total += size;
            documents.append({"project:" + root.absolutePath() + "/" + relative, result.text});
        }
    }
    if (documents.isEmpty()) return {false, "No se encontraron archivos de texto compatibles para indexar."};
    return store(indexDir, documents);
}

IndexResult indexFile(const QString &path, const QString &indexDir) {
    const QFileInfo info(path);
    if (!info.isFile() || info.isSymLink()) return {false, "Selecciona un archivo normal sin enlace simbólico."};
    const auto result = FileTools::readFile(info.absolutePath(), info.fileName());
    if (!result.ok) return {false, result.text};
    return store(indexDir, {{"file:" + info.absoluteFilePath(), result.text}});
}
