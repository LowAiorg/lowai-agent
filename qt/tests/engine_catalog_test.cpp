#include "catalog.h"
#include <QtTest>

class EngineCatalogTest : public QObject {
    Q_OBJECT
private slots:
    void loadsKnownModel();
};
void EngineCatalogTest::loadsKnownModel() {
    QString error;
    const auto models = ModelCatalog::entries(&error);
    QVERIFY2(error.isEmpty(), qPrintable(error));
    QVERIFY(models.size() >= 22);
    const auto model = ModelCatalog::find("qwen2.5-1.5b", &error);
    QVERIFY2(error.isEmpty(), qPrintable(error));
    QCOMPARE(model.value("sha256").toString().size(), 64);
    const auto coder = ModelCatalog::find("deepseek-coder-v2-lite", &error);
    QVERIFY2(error.isEmpty(), qPrintable(error));
    QVERIFY(coder.value("url").toString().endsWith("DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf"));
    QCOMPARE(coder.value("sha256").toString(), QStringLiteral("603bd3f8a0281d16571da7c08bd661ee17ff0d1be6fcbd1b42242da257ef0bb8"));
    QVERIFY(ModelCatalog::find("../modelo", &error).isEmpty());
    QVERIFY(!error.isEmpty());
}
QTEST_GUILESS_MAIN(EngineCatalogTest)
#include "engine_catalog_test.moc"
