#include "knowledge.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QHash>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QRegularExpression>
#include <QSet>
#include <algorithm>
#include <vector>

namespace {
constexpr qint64 maxFile = 16 * 1024 * 1024;
constexpr qint64 maxLine = 512 * 1024;

// A match goes into the system message, so a false positive also invalidates
// the chat prefix. Match complete words/identifiers, including short names
// such as Qt and C++, and count each search term only once.
QStringList searchTerms(const QString &query) {
    static const auto ignored = QSet<QString>{
        "a", "al", "algo", "algún", "alguna", "algunas", "alguno", "algunos",
        "ante", "así", "cada", "como", "cómo", "con", "cual", "cuál", "cuáles",
        "cuando", "cuándo", "de", "del", "desde", "donde", "dónde", "el", "ella",
        "ellas", "ellos", "en", "entre", "era", "eres", "es", "esa", "ese", "eso",
        "esta", "está", "estas", "este", "esto", "estos", "ha", "han", "hasta",
        "hay", "he", "la", "las", "le", "les", "lo", "los", "me", "mi", "mis",
        "nos", "o", "para", "pero", "por", "porque", "que", "qué", "quien", "quién",
        "se", "si", "sí", "sin", "sobre", "son", "su", "sus", "te", "ti", "tiene",
        "tú", "tu", "tus", "un", "una", "unas", "uno", "unos", "y", "ya", "yo"
    };
    static const QRegularExpression word(R"([\p{L}\p{M}\p{N}_]+(?:\+\+|#)?)");
    QStringList terms;
    auto matches = word.globalMatch(query.toCaseFolded());
    while (matches.hasNext() && terms.size() < 32) {
        const auto term = matches.next().captured();
        if (term.size() <= 200 && !ignored.contains(term) && !terms.contains(term))
            terms.append(term);
    }
    return terms;
}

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
    const auto words = searchTerms(query);
    QStringList patterns;
    for (const auto &word : words) patterns.append(QRegularExpression::escape(word));
    const QRegularExpression matcher(
        QStringLiteral(R"((?<!\w)(?:%1)(?!\w))").arg(patterns.join('|')),
        QRegularExpression::UseUnicodePropertiesOption | QRegularExpression::CaseInsensitiveOption);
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
        if (removed || words.isEmpty()) continue;
        const auto content = entry.value("content").toString();
        struct Match { qsizetype position; QString term; };
        QVector<Match> matched;
        QSet<QString> found;
        auto matches = matcher.globalMatch(content);
        while (matches.hasNext() && matched.size() < 20000) {
            const auto match = matches.next();
            const auto term = match.captured().toCaseFolded();
            matched.append({match.capturedStart(), term});
            found.insert(term);
        }
        if (!matched.isEmpty()) {
            // Pick the 1200-character window containing the most distinct search
            // terms, breaking ties by total matches, instead of always taking the
            // first occurrence in a long document.
            const qsizetype length = qMin<qsizetype>(1200, content.size());
            const qsizetype maxStart = std::max<qsizetype>(0, content.size() - length);
            QHash<QString, int> counts;
            int distinct = 0;
            int total = 0;
            std::size_t left = 0, right = 0;
            qsizetype bestStart = -1;
            int bestDistinct = -1;
            int bestTotal = -1;
            qsizetype previousStart = -1;
            for (const auto &candidate : matched) {
                const auto start = std::clamp<qsizetype>(candidate.position - 400, 0, maxStart);
                if (start == previousStart) continue;
                previousStart = start;
                while (left < right && matched[left].position < start) {
                    const auto &term = matched[left].term;
                    if (--counts[term] == 0) --distinct;
                    --total;
                    ++left;
                }
                while (right < matched.size() && matched[right].position < start + length) {
                    const auto &term = matched[right].term;
                    if (counts[term]++ == 0) ++distinct;
                    ++total;
                    ++right;
                }
                if (distinct > bestDistinct ||
                    (distinct == bestDistinct && total > bestTotal)) {
                    bestStart = start;
                    bestDistinct = distinct;
                    bestTotal = total;
                }
            }
            if (bestStart < 0) bestStart = std::clamp<qsizetype>(matched.front().position - 400, 0, maxStart);
            hits.push_back({int(found.size()), order, source, content.mid(bestStart, length)});
        }
        ++order;
    }
    std::stable_sort(hits.begin(), hits.end(), [](const Hit &a, const Hit &b) {
        return a.score == b.score ? a.order > b.order : a.score > b.score;
    });
    QString context;
    for (size_t i = 0; i < std::min<size_t>(3, hits.size()); ++i) {
        const auto part = QString("Fuente: %1\n%2\n").arg(hits[i].source.left(300), hits[i].content);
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
