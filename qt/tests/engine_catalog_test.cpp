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
    QVERIFY(ModelCatalog::find("../modelo", &error).isEmpty());
    QVERIFY(!error.isEmpty());
}
QTEST_GUILESS_MAIN(EngineCatalogTest)
#include "engine_catalog_test.moc"
