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
QString foldAccents(QString text) {
    text = text.normalized(QString::NormalizationForm_D);
    QString out;
    out.reserve(text.size());
    for (const QChar ch : text) {
        const auto category = ch.category();
        if (category == QChar::Mark_NonSpacing || category == QChar::Mark_SpacingCombining ||
            category == QChar::Mark_Enclosing)
            continue;
        out.append(ch);
    }
    return out.toLower();
}

QStringList queryExpansions(const QString &foldedTerm) {
    static const QHash<QString, QStringList> expansions{
        {"diccionario", {"dictionary", "dict"}},
        {"diccionarios", {"dictionary", "dictionaries", "dict"}},
        {"lista", {"list", "lists"}},
        {"listas", {"list", "lists"}},
        {"funcion", {"function", "functions", "def"}},
        {"funciones", {"function", "functions", "def"}},
        {"variable", {"variable", "variables"}},
        {"variables", {"variable", "variables"}},
        {"puntero", {"pointer", "pointers"}},
        {"punteros", {"pointer", "pointers"}},
        {"arreglo", {"array", "arrays"}},
        {"arreglos", {"array", "arrays"}},
        {"matriz", {"array", "matrix", "arrays"}},
        {"matrices", {"array", "matrix", "arrays"}},
        {"cadena", {"string", "strings"}},
        {"cadenas", {"string", "strings"}},
        {"texto", {"text", "string"}},
        {"bucle", {"loop", "loops"}},
        {"bucles", {"loop", "loops"}},
        {"ciclo", {"loop", "loops"}},
        {"clase", {"class", "classes"}},
        {"clases", {"class", "classes"}},
        {"objeto", {"object", "objects"}},
        {"metodo", {"method", "methods"}},
        {"metodos", {"method", "methods"}},
        {"modulo", {"module", "modules"}},
        {"modulos", {"module", "modules"}},
        {"paquete", {"package", "packages"}},
        {"archivo", {"file", "files"}},
        {"archivos", {"file", "files"}},
        {"fichero", {"file", "files"}},
        {"leer", {"read", "reads", "reading"}},
        {"escribir", {"write", "writes", "writing", "written"}},
        {"compilar", {"compile", "compiler", "compilation"}},
        {"compilador", {"compiler", "compile"}},
        {"depurar", {"debug", "debugger"}},
        {"depuracion", {"debug", "debugging"}},
        {"depurador", {"debugger", "debug"}},
        {"error", {"error", "errors"}},
        {"errores", {"error", "errors"}},
        {"excepcion", {"exception", "exceptions"}},
        {"excepciones", {"exception", "exceptions"}},
        {"memoria", {"memory"}},
        {"asignar", {"allocate", "allocation", "assign"}},
        {"asignacion", {"allocation", "assignment"}},
        {"reservar", {"allocate", "allocation", "malloc"}},
        {"liberar", {"free", "release"}},
        {"recursion", {"recursion", "recursive"}},
        {"recursivo", {"recursive", "recursion"}},
        {"recursiva", {"recursive", "recursion"}},
        {"ordenar", {"sort", "sorting"}},
        {"ordenacion", {"sorting", "sort"}},
        {"buscar", {"search", "searching", "find"}},
        {"busqueda", {"search", "searching", "lookup"}},
        {"entero", {"integer", "int"}},
        {"enteros", {"integer", "int"}},
        {"flotante", {"float", "floating"}},
        {"caracter", {"char", "character"}},
        {"caracteres", {"char", "characters"}},
        {"estructura", {"struct", "structure", "structures"}},
        {"estructuras", {"struct", "structure", "structures"}},
        {"referencia", {"reference", "references"}},
        {"referencias", {"reference", "references"}},
        {"hilo", {"thread", "threading"}},
        {"hilos", {"thread", "threads"}},
        {"proceso", {"process", "processes"}},
        {"procesos", {"process", "processes"}},
        {"fecha", {"date", "time", "datetime"}},
        {"fechas", {"date", "dates", "datetime"}},
        {"tiempo", {"time", "datetime"}},
        {"prueba", {"test", "testing"}},
        {"pruebas", {"test", "tests", "testing"}},
        {"biblioteca", {"library", "libraries"}},
        {"bibliotecas", {"library", "libraries"}},
        {"decorador", {"decorator", "decorators"}},
        {"decoradores", {"decorator", "decorators"}},
        {"generador", {"generator", "generators"}},
        {"generadores", {"generator", "generators"}},
        {"iterador", {"iterator", "iterators"}},
        {"iteradores", {"iterator", "iterators"}},
        {"contexto", {"context"}},
        {"concurrencia", {"concurrency", "concurrent"}},
        {"servidor", {"server"}},
        {"servidores", {"server", "servers"}},
        {"cliente", {"client", "clients"}},
        {"interfaz", {"interface", "interfaces"}},
        {"herencia", {"inheritance", "inherit"}},
        {"heredar", {"inherit", "inheritance"}},
        {"argumento", {"argument", "arguments"}},
        {"argumentos", {"argument", "arguments"}},
        {"parametro", {"parameter", "parameters"}},
        {"parametros", {"parameter", "parameters"}},
        {"retorno", {"return"}},
        {"devolver", {"return"}},
        {"salida", {"output"}},
        {"entrada", {"input"}},
        {"grafico", {"graph", "plot", "chart"}},
        {"graficos", {"graph", "plots", "charts"}},
        {"imagen", {"image", "images"}},
        {"contiene", {"contain", "contains"}},
        {"informacion", {"information"}},
        {"introduccion", {"introduction"}},
        {"numero", {"number", "numbers"}},
        {"numeros", {"number", "numbers"}},
        {"termina", {"end", "ends", "terminate", "terminates", "terminated"}},
        {"terminar", {"end", "ends", "terminate", "terminates", "terminated"}},
        {"oracion", {"sentence", "sentences"}},
        {"oraciones", {"sentence", "sentences"}},
        {"imagenes", {"image", "images"}},
        {"datos", {"data"}},
        {"base", {"database"}},
        {"crecer", {"grow", "grows", "growing", "growth"}},
        {"tamano", {"size", "sizes"}},
        {"fijo", {"fixed"}},
        {"fija", {"fixed"}},
        {"versionar", {"version", "versions", "versioning"}},
        {"versionado", {"version", "versions", "versioning"}},
        {"versionada", {"version", "versions", "versioning"}},
        {"version", {"version", "versions"}},
        {"lectura", {"read", "reads", "reading"}},
        {"lecturas", {"read", "reads", "reading"}},
        {"escritura", {"write", "writes", "writing", "written"}},
        {"escrituras", {"write", "writes", "writing", "written"}},
        {"detectar", {"detect", "detects", "detecting", "detection"}},
        {"detecta", {"detect", "detects", "detecting", "detection"}},
        {"detectan", {"detect", "detects", "detecting", "detection"}},
        {"alternativa", {"alternative", "alternatives"}},
        {"alternativo", {"alternative", "alternatives"}},
        {"alternativas", {"alternative", "alternatives"}},
        {"encadenar", {"chain", "chains", "chaining"}},
        {"encadenamiento", {"chain", "chaining"}},
        {"llamada", {"call", "calls", "called", "calling"}},
        {"llamadas", {"call", "calls", "called", "calling"}},
        {"atributo", {"attribute", "attributes"}},
        {"atributos", {"attribute", "attributes"}},
        {"definir", {"define", "defines", "defined", "definition"}},
        {"define", {"define", "defines", "defined", "definition"}},
        {"nombre", {"name", "names"}},
        {"nombres", {"name", "names"}},
        {"programa", {"program", "programs"}},
        {"programas", {"program", "programs"}},
        {"nivel", {"level", "levels"}},
        {"niveles", {"level", "levels"}},
        {"anidado", {"nested"}},
        {"anidada", {"nested"}},
        {"anidados", {"nested"}},
        {"anidadas", {"nested"}},
        {"division", {"division", "divisions"}},
        {"divisiones", {"division", "divisions"}},
        {"parrafo", {"paragraph", "paragraphs"}},
        {"parrafos", {"paragraph", "paragraphs"}},
        {"condicion", {"condition", "conditions"}},
        {"condiciones", {"condition", "conditions"}},
        {"contener", {"contain", "contains"}},
        {"regresion", {"regression", "regressions"}},
        {"regresiones", {"regression", "regressions"}},
        {"etiqueta", {"label", "labels"}},
        {"etiquetas", {"label", "labels"}},
        {"descargar", {"download", "downloads"}},
        {"guia", {"guide", "guides"}},
        {"estilo", {"style", "styles"}},
        {"asume", {"assume", "assumes"}},
        {"asumir", {"assume", "assumes"}},
        {"estandar", {"standard", "standards"}},
        {"estandares", {"standard", "standards"}},
        {"recomienda", {"recommend", "recommended", "recommendation"}},
        {"recomendar", {"recommend", "recommended", "recommendation"}},
        {"recomendado", {"recommend", "recommended", "recommendation"}},
        {"recomendada", {"recommend", "recommended", "recommendation"}},
        {"compilacion", {"compilation", "compile", "compiler"}},
        {"ejecutar", {"execute", "executes", "run", "runs"}},
        {"ejecuta", {"execute", "executes", "run", "runs"}},
        {"autor", {"author", "authors"}},
        {"marca", {"mark", "marks", "marked"}},
        {"marcar", {"mark", "marks", "marked"}},
        {"resuelto", {"resolved", "resolve"}},
        {"resueltos", {"resolved", "resolve"}},
        {"imagen", {"image", "images"}},
    };
    return expansions.value(foldedTerm);
}

QString accentInsensitivePattern(const QString &foldedTerm) {
    QString pattern;
    for (const QChar ch : foldedTerm) {
        switch (ch.unicode()) {
        case 'a': pattern += QStringLiteral("[aáàäâã]"); break;
        case 'e': pattern += QStringLiteral("[eéèëê]"); break;
        case 'i': pattern += QStringLiteral("[iíìïî]"); break;
        case 'o': pattern += QStringLiteral("[oóòöôõ]"); break;
        case 'u': pattern += QStringLiteral("[uúùüû]"); break;
        case 'n': pattern += QStringLiteral("[nñ]"); break;
        case 'c': pattern += QStringLiteral("[cç]"); break;
        default: pattern += QRegularExpression::escape(QString(ch)); break;
        }
    }
    return pattern;
}

struct QueryTerm {
    QString text;
    double weight = 1.0;
    int group = 0;
};

QVector<QueryTerm> searchTerms(const QString &query) {
    static const auto ignored = QSet<QString>{
        "a", "al", "algo", "algun", "alguna", "algunas", "alguno", "algunos",
        "ante", "asi", "cada", "como", "con", "cual", "cuales",
        "cuando", "de", "del", "desde", "donde", "el", "ella",
        "ellas", "ellos", "en", "entre", "era", "eres", "es", "esa", "ese", "eso",
        "esta", "estas", "este", "esto", "estos", "ha", "han", "hasta",
        "hay", "he", "la", "las", "le", "les", "lo", "los", "me", "mi", "mis",
        "nos", "o", "para", "pero", "por", "porque", "que", "quien",
        "se", "si", "sin", "sobre", "son", "su", "sus", "te", "ti", "tiene",
        "tu", "tus", "un", "una", "unas", "uno", "unos", "y", "ya", "yo",
        "puede", "pueden", "podria", "podrian", "debe", "deben", "deberia",
        "hace", "hacen", "hacer", "sirve", "sirven", "segun", "mediante", "solo",
        "explica", "explicar", "funciona", "funcionan",
        "the", "an", "and", "are", "as", "at", "by", "for", "from", "in", "is",
        "it", "of", "on", "or", "that", "this", "to", "with"
    };
    static const QRegularExpression word(R"([\p{L}\p{M}\p{N}_]+(?:\+\+|#)?)");
    QVector<QueryTerm> terms;
    QSet<QString> seen;
    auto addTerm = [&](const QString &raw, double weight, int group) {
        if (terms.size() >= 40) return;
        const auto term = foldAccents(raw);
        if (!term.isEmpty() && term.size() <= 200 && !ignored.contains(term) &&
            !seen.contains(term)) {
            seen.insert(term);
            terms.append({term, weight, group});
        }
    };
    auto matches = word.globalMatch(foldAccents(query));
    while (matches.hasNext()) {
        const auto raw = matches.next().captured();
        const auto term = foldAccents(raw);
        if (term.isEmpty() || term.size() > 200 || ignored.contains(term) ||
            seen.contains(term))
            continue;
        const int group = terms.size();
        addTerm(raw, 1.0, group);
    }
    const auto base = terms;
    for (const auto &term : base) {
        for (const auto &extra : queryExpansions(term.text))
            addTerm(extra, 0.5, term.group);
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
    const auto terms = searchTerms(query);
    if (terms.isEmpty()) return {true, {}, {}};
    QVector<QString> patterns;
    QHash<QString, int> termIndex;
    for (int i = 0; i < terms.size(); ++i) {
        termIndex.insert(terms[i].text, i);
        patterns.append(accentInsensitivePattern(terms[i].text));
    }
    const QRegularExpression matcher(
        QStringLiteral(R"((?<!\w)(?:%1)(?!\w))").arg(patterns.join('|')),
        QRegularExpression::UseUnicodePropertiesOption | QRegularExpression::CaseInsensitiveOption);
    struct Document {
        int order = 0;
        QString source;
        QString content;
    };
    QVector<Document> documents;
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
        documents.append({order++, source, entry.value("content").toString()});
    }
    if (documents.isEmpty()) return {true, {}, {}};

    struct Match { qsizetype position; int term; };
    struct Candidate {
        int order = 0;
        QString source;
        QString content;
        QVector<Match> matches;
        QVector<int> counts;
        QVector<int> foundTerms;
    };
    QVector<Candidate> candidates;
    QVector<int> documentFrequency(terms.size(), 0);
    for (const auto &document : documents) {
        QVector<Match> matched;
        QVector<int> counts(terms.size(), 0);
        QVector<int> found;
        auto matches = matcher.globalMatch(document.content);
        while (matches.hasNext() && matched.size() < 20000) {
            const auto match = matches.next();
            const auto folded = foldAccents(match.captured());
            const auto it = termIndex.constFind(folded);
            if (it == termIndex.constEnd()) continue;
            const int index = it.value();
            if (counts[index]++ == 0) {
                found.append(index);
                ++documentFrequency[index];
            }
            matched.append({match.capturedStart(), index});
        }
        if (!matched.isEmpty())
            candidates.append({document.order, document.source, document.content,
                               std::move(matched), std::move(counts), std::move(found)});
    }
    const double corpus = double(qMax<qsizetype>(1, documents.size()));
    QVector<double> idf(terms.size(), 1.0);
    for (int i = 0; i < terms.size(); ++i)
        idf[i] = std::log((corpus + 1.0) / (double(documentFrequency[i]) + 1.0)) + 1.0;

    struct Hit { double score; int totalMatches; int order; QString source; QString content; };
    QVector<Hit> hits;
    for (const auto &candidate : candidates) {
        // Pick the 1200-character window containing the best weighted set of
        // distinct query terms, breaking ties by total matches. Score the hit
        // from that window so a table of contents with terms spread across
        // the whole page does not outrank a relevant paragraph.
        const qsizetype length = qMin<qsizetype>(800, candidate.content.size());
        const qsizetype maxStart = std::max<qsizetype>(0, candidate.content.size() - length);
        QVector<int> windowCounts(terms.size(), 0);
        QVector<int> bestCounts;
        double windowDistinctWeight = 0.0;
        int windowTotal = 0;
        std::size_t left = 0, right = 0;
        qsizetype bestStart = -1;
        double bestDistinctWeight = -1.0;
        int bestTotal = -1;
        qsizetype previousStart = -1;
        for (const auto &match : candidate.matches) {
            const auto start = std::clamp<qsizetype>(match.position - 400, 0, maxStart);
            if (start == previousStart) continue;
            previousStart = start;
            while (left < right && candidate.matches[left].position < start) {
                const int index = candidate.matches[left].term;
                if (--windowCounts[index] == 0)
                    windowDistinctWeight -= terms[index].weight;
                --windowTotal;
                ++left;
            }
            while (right < candidate.matches.size() &&
                   candidate.matches[right].position < start + length) {
                const int index = candidate.matches[right].term;
                if (windowCounts[index]++ == 0)
                    windowDistinctWeight += terms[index].weight;
                ++windowTotal;
                ++right;
            }
            if (windowDistinctWeight > bestDistinctWeight ||
                (windowDistinctWeight == bestDistinctWeight && windowTotal > bestTotal)) {
                bestStart = start;
                bestDistinctWeight = windowDistinctWeight;
                bestTotal = windowTotal;
                bestCounts = windowCounts;
            }
        }
        if (bestStart < 0) {
            bestStart = std::clamp<qsizetype>(candidate.matches.front().position - 400, 0, maxStart);
            bestCounts = windowCounts;
        }
        double score = 0.0;
        double weightedDistinct = 0.0;
        int totalMatches = 0;
        QSet<int> groups;
        for (int index = 0; index < terms.size(); ++index) {
            const int count = bestCounts.value(index, 0);
            if (count <= 0) continue;
            score += terms[index].weight * idf[index] * (1.0 + std::log1p(double(count)));
            if (!groups.contains(terms[index].group)) {
                groups.insert(terms[index].group);
                weightedDistinct += 1.0;
            }
            totalMatches += count;
        }
        if (totalMatches <= 0) continue;
        score += weightedDistinct * 1.5;
        hits.append({score, totalMatches, candidate.order, candidate.source,
                     candidate.content.mid(bestStart, length)});
    }
    std::stable_sort(hits.begin(), hits.end(), [](const Hit &a, const Hit &b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.totalMatches != b.totalMatches) return a.totalMatches > b.totalMatches;
        return a.order > b.order;
    });
    QString context;
    for (size_t i = 0; i < std::min<size_t>(2, size_t(hits.size())); ++i) {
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
