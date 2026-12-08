#include "knowledge.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QRegularExpression>
#include <algorithm>
#include <vector>

namespace {
constexpr qint64 maxFile = 16 * 1024 * 1024;
constexpr qint64 maxLine = 512 * 1024;
bool readBoundedLine(QFile &file, QByteArray *line, QString *error) {
    *line = file.readLine(maxLine + 1);
    if (line->size() > maxLine || (!line->endsWith('\n') && !file.atEnd())) {
        *error = "Una entrada de conocimiento supera el límite."; return false;
    }
    return true;
}
}

KnowledgeResult retrieveKnowledge(const QString &directory, const QString &query) {
    if (directory.isEmpty() || query.trimmed().isEmpty()) return {true, {}, {}};
    const QDir dir(directory);
    QStringList tombstones;
    QFile deleted(dir.filePath("knowledge_tombstones.jsonl"));
    if (deleted.exists()) {
        if (!deleted.open(QIODevice::ReadOnly) || deleted.size() > maxFile)
            return {false, {}, "No se pueden leer las exclusiones de conocimiento."};
        while (!deleted.atEnd()) {
            QByteArray line; QString error;
            if (!readBoundedLine(deleted, &line, &error)) return {false, {}, error};
            if (line.trimmed().isEmpty()) continue;
            QJsonParseError parse;
            const auto doc = QJsonDocument::fromJson("[" + line.trimmed() + "]", &parse);
            if (parse.error != QJsonParseError::NoError || doc.array().size() != 1 || !doc.array()[0].isString() || doc.array()[0].toString().isEmpty())
                return {false, {}, "Las exclusiones de conocimiento son inválidas; no se consultará el índice."};
            tombstones.append(doc.array()[0].toString());
        }
    }
    QFile index(dir.filePath("knowledge_index.jsonl"));
    if (!index.exists()) return {true, {}, {}};
    if (!index.open(QIODevice::ReadOnly) || index.size() > maxFile) return {false, {}, "No se puede leer el índice de conocimiento o es demasiado grande."};
    auto words = query.toLower().split(QRegularExpression("\\s+"), Qt::SkipEmptyParts);
    if (words.size() > 32) words = words.mid(0, 32);
    struct Hit { int score; int order; QString source; QString content; };
    std::vector<Hit> hits;
    int order = 0;
    while (!index.atEnd()) {
        QByteArray line; QString error;
        if (!readBoundedLine(index, &line, &error)) return {false, {}, error};
        if (line.trimmed().isEmpty()) continue;
        QJsonParseError parse;
        const auto doc = QJsonDocument::fromJson(line, &parse);
        if (parse.error != QJsonParseError::NoError || !doc.isObject()) return {false, {}, "El índice de conocimiento contiene JSON inválido."};
        const auto entry = doc.object();
        if (!entry.value("content").isString() || !entry.value("source").isString())
            return {false, {}, "El índice contiene una entrada incompleta."};
        const auto source = entry.value("source").toString();
        bool removed = false;
        for (const auto &prefix : tombstones) if (source.startsWith(prefix)) { removed = true; break; }
        if (removed) continue;
        const auto content = entry.value("content").toString();
        const auto folded = content.toLower();
        int score = 0;
        for (const auto &word : words) if (word.size() <= 200 && folded.contains(word)) ++score;
        if (score > 0) hits.push_back({score, order, source, content});
        ++order;
    }
    std::stable_sort(hits.begin(), hits.end(), [](const Hit &a, const Hit &b) {
        return a.score == b.score ? a.order > b.order : a.score > b.score;
    });
    QString context;
    for (size_t i = 0; i < std::min<size_t>(3, hits.size()); ++i) {
        const auto part = QString("Fuente: %1\n%2\n").arg(hits[i].source.left(300), hits[i].content.left(1200));
        context += part;
    }
    return {true, context, {}};
}

KnowledgeResult retrieveKnowledgeSources(const QString &legacyDir, const QString &indexDir, const QString &query) {
    auto first = retrieveKnowledge(legacyDir, query);
    if (!first.ok || indexDir.isEmpty()) return first;
    const auto normalize = [](const QString &path) {
        const auto info = QFileInfo(path);
        const auto canonical = info.canonicalFilePath();
        return canonical.isEmpty() ? info.absoluteFilePath() : canonical;
    };
    if (!legacyDir.isEmpty() && normalize(legacyDir) == normalize(indexDir)) return first;
    const auto second = retrieveKnowledge(indexDir, query);
    if (!second.ok) return second;
    if (!first.context.isEmpty() && !second.context.isEmpty()) first.context += '\n';
    first.context = (first.context + second.context).left(6000);
    return first;
}
