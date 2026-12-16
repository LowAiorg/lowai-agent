#include "mv2_search.h"

#include <QByteArray>
#include <QHash>
#include <QJsonDocument>
#include <QRegularExpression>
#include <QSet>
#include <QStringList>
#include <algorithm>
#include <cmath>

namespace {
constexpr int kMaxText = 1024 * 1024;

QString fold(QString text) {
    text = text.normalized(QString::NormalizationForm_D).toLower();
    QString out;
    out.reserve(text.size());
    for (const QChar character : text) {
        const auto category = character.category();
        if (category == QChar::Mark_NonSpacing || category == QChar::Mark_SpacingCombining ||
            category == QChar::Mark_Enclosing)
            continue;
        out.append(character);
    }
    return out;
}

// Returns the folded text and, for each folded UTF-16 unit, its originating
// position in the original string so snippets can be centered even when the
// query omits accents present in the document.
QString foldWithOrigins(const QString &text, QVector<int> *origins) {
    origins->clear();
    origins->reserve(text.size());
    QString out;
    out.reserve(text.size());
    for (int index = 0; index < text.size(); ++index) {
        QString piece;
        const bool pair = text.at(index).isHighSurrogate() && index + 1 < text.size() &&
                          text.at(index + 1).isLowSurrogate();
        piece = pair ? text.mid(index, 2) : QString(text.at(index));
        const auto start = index;
        if (pair) ++index;
        piece = piece.normalized(QString::NormalizationForm_D).toLower();
        for (const QChar character : piece) {
            const auto category = character.category();
            if (category == QChar::Mark_NonSpacing ||
                category == QChar::Mark_SpacingCombining ||
                category == QChar::Mark_Enclosing)
                continue;
            out.append(character);
            origins->append(start);
        }
    }
    return out;
}

const QSet<QString> &stopWords() {
    static const QSet<QString> words{
        "a", "al", "algo", "algun", "alguna", "algunas", "alguno", "algunos", "ante",
        "antes", "aqui", "asi", "aun", "con", "contra", "cual", "cuales", "cuando",
        "de", "del", "desde", "donde", "durante", "e", "el", "ella", "ellas", "ellos",
        "en", "entre", "era", "eran", "es", "esa", "esas", "ese", "eso", "esos",
        "esta", "estaba", "estado", "estamos", "estan", "estar", "estas", "este",
        "esto", "estos", "fue", "fueron", "ha", "habia", "han", "has", "hasta", "hay",
        "la", "las", "le", "les", "lo", "los", "mas", "me", "mi", "mis", "mucho",
        "muy", "nada", "ni", "no", "nos", "o", "otra", "otro", "para", "pero", "poco",
        "por", "porque", "que", "quien", "se", "ser", "si", "sin", "sobre", "son",
        "su", "sus", "te", "tiene", "tienen", "todo", "todos", "tu", "tus", "un",
        "una", "unas", "uno", "unos", "y", "ya", "yo",
        "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
        "you", "your", "have", "has", "not", "but", "his", "her", "its", "our",
    };
    return words;
}

QStringList queryWords(const QString &query) {
    static const QRegularExpression separator(QStringLiteral("[^\\p{L}\\p{N}]+"));
    QStringList words = fold(query).split(separator, Qt::SkipEmptyParts);
    QStringList result;
    QSet<QString> seen;
    for (const auto &word : words) {
        if (word.size() < 2 || word.size() > 80 || stopWords().contains(word) ||
            seen.contains(word))
            continue;
        seen.insert(word);
        result.append(word);
        if (result.size() >= 16) break;
    }
    return result;
}

QHash<QString, int> termCounts(const QString &text) {
    static const QRegularExpression separator(QStringLiteral("[^\\p{L}\\p{N}]+"));
    QHash<QString, int> counts;
    const auto words = fold(text).split(separator, Qt::SkipEmptyParts);
    counts.reserve(words.size());
    for (const auto &word : words) {
        if (word.size() < 2 || word.size() > 80 || stopWords().contains(word)) continue;
        ++counts[word];
    }
    return counts;
}

QString snippetFor(const QString &text, const QStringList &words) {
    QVector<int> origins;
    const auto folded = foldWithOrigins(text, &origins);
    for (const auto &word : words) {
        const auto foldedPosition = folded.indexOf(word);
        if (foldedPosition < 0) continue;
        const auto position = origins.value(foldedPosition, 0);
        const auto start = std::max<qsizetype>(0, position - 50);
        auto snippet = text.mid(start, 180).simplified();
        if (start > 0) snippet.prepend("…");
        if (start + 180 < text.size()) snippet.append("…");
        return snippet;
    }
    auto snippet = text.left(180).simplified();
    if (text.size() > 180) snippet.append("…");
    return snippet;
}

QString firstUserText(const QJsonArray &history) {
    for (const auto &value : history) {
        const auto message = value.toObject();
        if (message.value("role").toString() != "user") continue;
        const auto text = message.value("text").toString().simplified();
        if (!text.isEmpty()) return text;
    }
    return {};
}
}  // namespace

QVector<Mv2Conversation> extractMv2Conversations(const QJsonObject &report) {
    QVector<Mv2Conversation> conversations;
    QHash<QString, int> byId;
    for (const auto &segmentValue : report.value("segmentos").toArray()) {
        const auto segment = segmentValue.toObject();
        if (!segment.value("segmento").toString().startsWith("conversation_segments/"))
            continue;
        for (const auto &frameValue : segment.value("frames").toArray()) {
            const auto frame = frameValue.toObject();
            const auto bytes = QByteArray::fromBase64(
                frame.value("contenido_base64").toString().toLatin1());
            const auto record = QJsonDocument::fromJson(bytes).object();
            QJsonArray history;
            QString text;
            for (const auto &messageValue : record.value("messages").toArray()) {
                const auto message = messageValue.toObject();
                const auto role = message.value("role").toString().toLower();
                if (role != "user" && role != "assistant") continue;
                const auto content = message.value("content").toString();
                if (content.trimmed().isEmpty()) continue;
                QJsonObject entry{{"role", role}, {"text", content}};
                const auto timestamp = message.value("timestamp").toString();
                if (!timestamp.isEmpty()) entry.insert("timestamp", timestamp);
                history.append(entry);
                if (text.size() < kMaxText) text += content + '\n';
            }
            if (history.isEmpty()) continue;
            auto id = record.value("id").toString();
            const auto recordTitle = record.value("title").toString().simplified();
            const auto recordMemory = record.value("memory").toObject();
            const auto recordForgotten = record.value("memory_forget").toObject();
            if (!id.isEmpty() && byId.contains(id)) {
                auto &existing = conversations[byId.value(id)];
                for (const auto &entry : history) existing.history.append(entry);
                existing.text = (existing.text + '\n' + text).left(kMaxText);
                for (auto item = recordMemory.constBegin(); item != recordMemory.constEnd(); ++item)
                    existing.memory.insert(item.key(), item.value());
                for (auto item = recordForgotten.constBegin(); item != recordForgotten.constEnd(); ++item)
                    existing.forgotten.insert(item.key(), item.value());
                if (existing.firstMessage.isEmpty())
                    existing.firstMessage = firstUserText(history);
                if (!recordTitle.isEmpty()) existing.title = recordTitle;
                continue;
            }
            Mv2Conversation conversation;
            conversation.id = id;
            conversation.history = history;
            conversation.text = text.left(kMaxText);
            conversation.memory = recordMemory;
            conversation.forgotten = recordForgotten;
            conversation.firstMessage = firstUserText(history);
            conversation.title = recordTitle;
            if (conversation.title.isEmpty())
                conversation.title = conversation.firstMessage.left(60);
            if (conversation.title.isEmpty())
                conversation.title = QStringLiteral("Conversación recuperada");
            if (!id.isEmpty()) byId.insert(id, conversations.size());
            conversations.append(conversation);
        }
    }
    return conversations;
}

QVector<Mv2Match> searchMv2Conversations(const QVector<Mv2Conversation> &conversations,
                                         const QString &query, int limit) {
    if (limit <= 0 || conversations.isEmpty()) return {};
    const auto words = queryWords(query);
    if (words.isEmpty()) {
        QVector<Mv2Match> all;
        for (int index = 0; index < conversations.size(); ++index) {
            all.append({index, 0.0, conversations[index].text.left(180).simplified()});
            if (all.size() >= limit) break;
        }
        return all;
    }

    QVector<QHash<QString, int>> counts;
    counts.reserve(conversations.size());
    QHash<QString, int> documentFrequency;
    for (const auto &conversation : conversations) {
        auto terms = termCounts(conversation.text + '\n' + conversation.title);
        for (const auto &word : words)
            if (terms.value(word) > 0) ++documentFrequency[word];
        counts.append(std::move(terms));
    }

    QVector<Mv2Match> matches;
    const double documents = std::max<qsizetype>(1, conversations.size());
    for (int index = 0; index < conversations.size(); ++index) {
        double score = 0.0;
        const auto foldedTitle = fold(conversations[index].title);
        for (const auto &word : words) {
            const int frequency = counts[index].value(word);
            if (frequency <= 0) continue;
            const double idf = std::log((documents + 1.0) /
                                        (documentFrequency.value(word) + 1.0)) + 1.0;
            score += (1.0 + std::log(double(frequency))) * idf;
            if (foldedTitle.contains(word)) score += idf;
        }
        if (score <= 0.0) continue;
        matches.append({index, score, snippetFor(conversations[index].text, words)});
    }
    std::stable_sort(matches.begin(), matches.end(), [](const Mv2Match &left,
                                                        const Mv2Match &right) {
        if (left.score == right.score) return left.index < right.index;
        return left.score > right.score;
    });
    if (matches.size() > limit) matches.resize(limit);
    return matches;
}
