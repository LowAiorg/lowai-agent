#include "knowledge.h"

#include <QFile>
#include <QDir>
#include <QJsonDocument>
#include <QJsonObject>
#include <QTemporaryDir>
#include <QtTest>

class EngineKnowledgeTest : public QObject {
    Q_OBJECT
private slots:
    void retrievesWithoutModifyingAndHonorsDeletions();
    void failsClosedForInvalidTombstones();
    void searchesBothWithoutDuplicates();
    void ignoresUnrelatedChatAndFindsWholeTerms();
    void broadSyntheticCorpus();
    void expandsSpanishTermsAndMatchesAccents();
    void citesConciseUniquePassages();
    void retrievesRealProjectDocumentation();
    void normalizesSymbolicQueryTermsAndFiltersNoise();
    void prefersReadableSnippetAndEarliestTie();
};

void EngineKnowledgeTest::expandsSpanishTermsAndMatchesAccents() {
    QTemporaryDir directory;
    QFile index(directory.filePath("knowledge_index.jsonl"));
    QVERIFY(index.open(QIODevice::WriteOnly));
    const QList<QPair<QString, QString>> entries{
        {"python/book", "A dictionary maps keys to values with dict()."},
        {"python/functions", "A function is defined with def and returns a value."},
        {"c/pointers", "Pointers store memory addresses and use malloc."},
        {"docs/acentos", "La creación del índice requiere depuración."},
    };
    for (const auto &entry : entries)
        index.write(QJsonDocument(QJsonObject{{"source", entry.first},
                                              {"content", entry.second}})
                        .toJson(QJsonDocument::Compact) + '\n');
    index.close();
    const auto dictionary = retrieveKnowledge(directory.path(), "¿Qué es un diccionario en Python?");
    QVERIFY2(dictionary.ok, qPrintable(dictionary.error));
    QVERIFY(dictionary.context.contains("dictionary"));
    const auto function = retrieveKnowledge(directory.path(), "¿Cómo se define una función?");
    QVERIFY2(function.ok, qPrintable(function.error));
    QVERIFY(function.context.contains("function"));
    const auto pointer = retrieveKnowledge(directory.path(), "¿Qué es un puntero?");
    QVERIFY2(pointer.ok, qPrintable(pointer.error));
    QVERIFY(pointer.context.contains("Pointers"));
    const auto accents = retrieveKnowledge(directory.path(), "creacion indice depuracion");
    QVERIFY2(accents.ok, qPrintable(accents.error));
    QVERIFY(accents.context.contains("creación"));
}

void EngineKnowledgeTest::citesConciseUniquePassages() {
    QTemporaryDir directory;
    QFile index(directory.filePath("knowledge_index.jsonl"));
    QVERIFY(index.open(QIODevice::WriteOnly));
    const QString answer = "Un diccionario en Python asocia claves con valores y permite búsquedas rápidas.";
    const QString noisy = QString(3000, 'x') + " texto de relleno sin relación.";
    for (const auto &content : {answer + " " + noisy, noisy + " " + answer})
        index.write(QJsonDocument(QJsonObject{{"source", "python/libro"}, {"content", content}})
                        .toJson(QJsonDocument::Compact) + '\n');
    index.close();
    const auto result = retrieveKnowledge(directory.path(), "¿Qué es un diccionario en Python?");
    QVERIFY2(result.ok, qPrintable(result.error));
    QCOMPARE(result.context.count("asocia claves con valores"), 1);
    QVERIFY(result.context.contains("Un diccionario en Python"));
    QVERIFY(result.context.size() < 1500);
}

void EngineKnowledgeTest::retrievesRealProjectDocumentation() {
    QTemporaryDir directory;
    QFile index(directory.filePath("knowledge_index.jsonl"));
    QVERIFY(index.open(QIODevice::WriteOnly));
    const QStringList sources{"docs/SDD-MAESTRO.md", "docs/SMOLLM3-OPENCL.md",
                              "docs/REGISTRO-HISTORICO.md", "docs/SDD-PENDIENTES.md"};
    for (const auto &relative : sources) {
        const auto root = QStringLiteral(GENESYS_SOURCE_DIR);
        QFile source(root + "/" + relative);
        QVERIFY2(source.open(QIODevice::ReadOnly), qPrintable(relative));
        const auto content = QString::fromUtf8(source.readAll());
        index.write(QJsonDocument(QJsonObject{{"source", relative}, {"content", content}})
                        .toJson(QJsonDocument::Compact) + '\n');
    }
    index.close();

    const auto driver = retrieveKnowledge(directory.path(),
                                          "¿Qué controlador OpenCL NEO se usó?");
    QVERIFY2(driver.ok, qPrintable(driver.error));
    QVERIFY(driver.context.contains("24.35.030872"));

    const auto checks = retrieveKnowledge(
        directory.path(), "¿Cuántas comprobaciones pasó el diagnóstico de operadores OpenCL?");
    QVERIFY2(checks.ok, qPrintable(checks.error));
    QVERIFY(checks.context.contains("73 de 73"));

    const auto utf8 = retrieveKnowledge(directory.path(), "92da6238854f");
    QVERIFY2(utf8.ok, qPrintable(utf8.error));
    QVERIFY(utf8.context.contains("U+FFFD"));

    const auto percent = retrieveKnowledge(directory.path(), "¿Qué porcentaje bajó el turno 3?");
    QVERIFY2(percent.ok, qPrintable(percent.error));
    QVERIFY(percent.context.contains("94,3"));

    const auto absent = retrieveKnowledge(directory.path(), "¿Qué es un ornitorrinco?");
    QVERIFY(absent.ok);
    QVERIFY(absent.context.isEmpty());

    QFile tombstones(directory.filePath("knowledge_tombstones.jsonl"));
    QVERIFY(tombstones.open(QIODevice::WriteOnly));
    tombstones.write("\"docs/SMOLLM3-OPENCL.md\"\n\"docs/SDD-PENDIENTES.md\"\n");
    tombstones.close();
    const auto deleted = retrieveKnowledge(directory.path(),
                                           "¿Qué controlador OpenCL NEO se usó?");
    QVERIFY2(deleted.ok, qPrintable(deleted.error));
    QVERIFY(!deleted.context.contains("24.35.030872"));
}

void EngineKnowledgeTest::broadSyntheticCorpus() {
    QTemporaryDir directory;
    QFile index(directory.filePath("knowledge_index.jsonl"));
    QVERIFY(index.open(QIODevice::WriteOnly));
    const QList<QPair<QString, QString>> entries{
        {"docs/opencl", "OpenCL ejecuta kernels Q4_K y Q6_K en la GPU Intel."},
        {"docs/cpu", "La cuantización Q4_K usa AVX2 y FMA en CPU."},
        {"docs/qt-cmake", "Qt y CMake compilan C++17 con pruebas automáticas."},
        {"docs/sql", "PostgreSQL necesita ANALYZE y VACUUM tras DELETE."},
        {"docs/borrado", "La clave secreta es BORRAR-999."},
        {"docs/sesiones", "La cookie de sesión usa HttpOnly y SameSite."},
        {"docs/acentos", "La creación del índice requiere depuración."},
        {"docs/largo", QString(4000, 'x') + " Clave_unica_en_documento_largo al final."},
        {"docs/ruido", "Un osito predispuesto miró color_azul."},
    };
    for (const auto &entry : entries) {
        index.write(QJsonDocument(QJsonObject{{"source", entry.first},
                                              {"content", entry.second}})
                        .toJson(QJsonDocument::Compact) + '\n');
    }
    index.close();
    QFile tombstones(directory.filePath("knowledge_tombstones.jsonl"));
    QVERIFY(tombstones.open(QIODevice::WriteOnly));
    tombstones.write("\"docs/borrado\"\n");
    tombstones.close();

    struct QueryCase {
        const char *query;
        QStringList expected;
        QStringList absent;
    };
    const QList<QueryCase> cases{
        {"OpenCL Q4_K", {"kernels", "Q4_K"}, {}},
        {"AVX2 FMA", {"AVX2", "FMA"}, {}},
        {"Qt CMake C++17", {"Qt", "CMake", "C++17"}, {}},
        {"PostgreSQL DELETE VACUUM", {"PostgreSQL", "DELETE", "VACUUM"}, {}},
        {"clave secreta", {}, {"BORRAR-999", "secreto"}},
        {"Clave_unica_en_documento_largo", {"Clave_unica_en_documento_largo"}, {}},
        {"creación índice", {"creación", "índice"}, {}},
        {"cookie HttpOnly SameSite", {"cookie", "HttpOnly", "SameSite"}, {}},
        {"oso", {}, {}},
        {"color", {}, {}},
        {"puesto", {}, {}},
        {"de la", {}, {}},
        {"Qt PostgreSQL", {"Qt", "PostgreSQL"}, {}},
        {"Q4_K Q6_K", {"Q4_K", "Q6_K"}, {}},
    };
    for (const QueryCase &item : cases) {
        const auto result = retrieveKnowledge(directory.path(), item.query);
        QVERIFY2(result.ok, qPrintable(result.error));
        for (const QString &text : item.expected)
            QVERIFY2(result.context.contains(text), item.query);
        for (const QString &text : item.absent)
            QVERIFY2(!result.context.contains(text), item.query);
    }
    const auto empty = retrieveKnowledge(directory.path(), "   ");
    QVERIFY(empty.ok);
    QVERIFY(empty.context.isEmpty());
}

void EngineKnowledgeTest::ignoresUnrelatedChatAndFindsWholeTerms() {
    QTemporaryDir directory;
    QFile index(directory.filePath("knowledge_index.jsonl"));
    QVERIFY(index.open(QIODevice::WriteOnly));
    const QString content = "La creación de proyectos en Qt. Un osito. predispuesto. "
                            "color_azul. " + QString(2000, 'x') + " Clave_unica en C++.";
    index.write(QJsonDocument(QJsonObject{{"source", "manual"}, {"content", content}})
                    .toJson(QJsonDocument::Compact) + '\n');
    index.close();
    for (const auto &query : {"¿Qué es un oso?", "¿Qué color tiene la luna?", "de la", "puesto"}) {
        const auto result = retrieveKnowledge(directory.path(), query);
        QVERIFY2(result.ok, qPrintable(result.error));
        QVERIFY2(result.context.isEmpty(), query);
    }
    for (const auto &query : {"¿Qué es CLAVE_UNICA?", "C++"}) {
        const auto result = retrieveKnowledge(directory.path(), query);
        QVERIFY2(result.context.contains("Clave_unica"), query);
    }
    QVERIFY(retrieveKnowledge(directory.path(), "¿Qt?").context.contains("proyectos"));
    QVERIFY(retrieveKnowledge(directory.path(), "¡CREACIÓN!").context.contains("proyectos"));
}

void EngineKnowledgeTest::normalizesSymbolicQueryTermsAndFiltersNoise() {
    QTemporaryDir directory;
    QFile index(directory.filePath("knowledge_index.jsonl"));
    QVERIFY(index.open(QIODevice::WriteOnly));
    const QList<QPair<QString, QString>> entries{
        {"c++/libro", "C++ es un lenguaje de programación compilado con plantillas y punteros."},
        {"cobol/manual", "C-40-KEYS. MOVE ZERO TO LINE-GROUP. ZA-EXIT. EXIT."},
        {"c++/github", R"({"props":{"featureFlags":[]},"payload":"\u003carticle\u003e C++ itemprop=\"text\" basura de script"})"},
    };
    for (const auto &entry : entries)
        index.write(QJsonDocument(QJsonObject{{"source", entry.first}, {"content", entry.second}})
                        .toJson(QJsonDocument::Compact) + "\n");
    index.close();
    for (const auto &query : {"que me puedes decir de c++", "que me puedes decir de c**",
                              "C**", "C##", "c++"}) {
        const auto result = retrieveKnowledge(directory.path(), query);
        QVERIFY2(result.ok, qPrintable(result.error));
        QVERIFY2(result.context.contains("lenguaje de programación"), query);
        QVERIFY2(!result.context.contains("COBOL"), query);
        QVERIFY2(!result.context.contains("featureFlags"), query);
        QVERIFY2(!result.context.contains("itemprop"), query);
    }
}

void EngineKnowledgeTest::prefersReadableSnippetAndEarliestTie() {
    QTemporaryDir directory;
    QFile index(directory.filePath("knowledge_index.jsonl"));
    QVERIFY(index.open(QIODevice::WriteOnly));
    const QString noise = QString("{\"props\":{\"featureFlags\":[]},\"payload\":\"C++ C++ C++\"}") +
                          QString(500, 'x') + "\n";
    const QString content = noise +
        "C++ es un lenguaje de programación con plantillas.\n"
        "5.7.3 The EXIT statement\n"
        "The EXIT verb in COBOL is documented and ignored in the object program.\n"
        "ZA-EXIT. EXIT. MOVE ZERO TO LINE-GROUP.\n";
    index.write(QJsonDocument(QJsonObject{{"source", "c++/manual"}, {"content", content}})
                    .toJson(QJsonDocument::Compact) + "\n");
    index.close();
    auto result = retrieveKnowledge(directory.path(), "C++");
    QVERIFY2(result.ok, qPrintable(result.error));
    QVERIFY(result.context.contains("plantillas"));
    QVERIFY(!result.context.contains("featureFlags"));
    result = retrieveKnowledge(directory.path(), "sentencia EXIT en COBOL");
    QVERIFY2(result.ok, qPrintable(result.error));
    QVERIFY(result.context.contains("EXIT verb"));
}

void EngineKnowledgeTest::retrievesWithoutModifyingAndHonorsDeletions() {
    QTemporaryDir directory;
    QFile index(directory.filePath("knowledge_index.jsonl"));
    QVERIFY(index.open(QIODevice::WriteOnly));
    const auto one = QJsonDocument(QJsonObject{{"source", "manual/activo"}, {"content", "La clave color es azul."}}).toJson(QJsonDocument::Compact) + '\n';
    const auto two = QJsonDocument(QJsonObject{{"source", "manual/borrado"}, {"content", "La clave color es secreto."}}).toJson(QJsonDocument::Compact) + '\n';
    index.write(one + two); index.close();
    QFile tombstones(directory.filePath("knowledge_tombstones.jsonl"));
    QVERIFY(tombstones.open(QIODevice::WriteOnly)); tombstones.write("\"manual/borrado\"\n"); tombstones.close();
    const auto result = retrieveKnowledge(directory.path(), "color");
    QVERIFY2(result.ok, qPrintable(result.error));
    QVERIFY(result.context.contains("azul"));
    QVERIFY(!result.context.contains("secreto"));
    QVERIFY(index.open(QIODevice::ReadOnly)); QCOMPARE(index.readAll(), one + two);
}

void EngineKnowledgeTest::searchesBothWithoutDuplicates() {
    QTemporaryDir directory;
    const auto old = directory.filePath("old"), fresh = directory.filePath("fresh");
    QVERIFY(QDir().mkdir(old)); QVERIFY(QDir().mkdir(fresh));
    QFile a(old + "/knowledge_index.jsonl"); QVERIFY(a.open(QIODevice::WriteOnly));
    a.write("{\"source\":\"old\",\"content\":\"clave antiguo\"}\n"); a.close();
    QFile b(fresh + "/knowledge_index.jsonl"); QVERIFY(b.open(QIODevice::WriteOnly));
    b.write("{\"source\":\"new\",\"content\":\"clave nuevo\"}\n"); b.close();
    const auto both = retrieveKnowledgeSources(old, fresh, "clave");
    QVERIFY(both.ok); QVERIFY(both.context.contains("antiguo")); QVERIFY(both.context.contains("nuevo"));
    const auto same = retrieveKnowledgeSources(old, old, "clave");
    QCOMPARE(same.context.count("antiguo"), 1);
}

void EngineKnowledgeTest::failsClosedForInvalidTombstones() {
    QTemporaryDir directory;
    QFile index(directory.filePath("knowledge_index.jsonl")); QVERIFY(index.open(QIODevice::WriteOnly));
    index.write("{\"source\":\"a\",\"content\":\"palabra\"}\n"); index.close();
    QFile tombstones(directory.filePath("knowledge_tombstones.jsonl")); QVERIFY(tombstones.open(QIODevice::WriteOnly));
    tombstones.write("mal formado\n"); tombstones.close();
    const auto result = retrieveKnowledge(directory.path(), "palabra");
    QVERIFY(!result.ok); QVERIFY(result.context.isEmpty());
}

QTEST_GUILESS_MAIN(EngineKnowledgeTest)
#include "engine_knowledge_test.moc"
