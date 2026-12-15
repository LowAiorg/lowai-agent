#include "settings.h"

#include <QFile>
#include <QJsonDocument>
#include <QJsonObject>
#include <QTemporaryDir>
#include <QtTest>

class EngineSettingsTest : public QObject {
    Q_OBJECT
private slots:
    void loadsExistingConfigurationWithoutChanges();
    void rejectsUnsupportedGpuAndCache();
    void overrideIsIndependentAndValidated();
};

void EngineSettingsTest::loadsExistingConfigurationWithoutChanges() {
    QTemporaryDir directory;
    QJsonObject model{{"path", "/tmp/modelo.gguf"}, {"n_ctx", 4096}, {"chat_template", "auto"}, {"kv_type_k", "f16"}, {"kv_type_v", "f16"}};
    QJsonObject config{{"version", 1}, {"model", model}, {"developer_mode", true}, {"developer_prompt", "Personalizado"}, {"generation", QJsonObject{{"max_tokens", 100}, {"temp", 0.6}, {"top_k", 20}, {"top_p", 0.9}}}, {"genesys_da_inference", QJsonObject{{"n_batch", 128}}}};
    const auto original = QJsonDocument(config).toJson();
    QFile file(directory.filePath("config.json")); QVERIFY(file.open(QIODevice::WriteOnly)); file.write(original); file.close();
    QProcessEnvironment env; env.insert("GENESYS_HOME", directory.path());
    EngineSettings settings; QString error;
    QVERIFY2(loadEngineSettings(env, &settings, &error), qPrintable(error));
    QCOMPARE(settings.modelPath, QString("/tmp/modelo.gguf"));
    QCOMPARE(settings.context, 4096); QCOMPARE(settings.maxTokens, 100);
    QCOMPARE(settings.temperature, 0.6); QCOMPARE(settings.topK, 20); QCOMPARE(settings.topP, 0.9); QCOMPARE(settings.batch, 128);
    QCOMPARE(settings.systemPrompt, QString("Personalizado"));
    QVERIFY(file.open(QIODevice::ReadOnly)); QCOMPARE(file.readAll(), original);
    env.insert("GENESYS_CPP_MODEL", "/tmp/nuevo.gguf");
    env.insert("GENESYS_CPP_PRESERVE_CONFIG", "1");
    QVERIFY2(loadEngineSettings(env, &settings, &error), qPrintable(error));
    QCOMPARE(settings.modelPath, QString("/tmp/nuevo.gguf"));
    QCOMPARE(settings.context, 4096);
    QCOMPARE(settings.temperature, 0.6);
}

void EngineSettingsTest::rejectsUnsupportedGpuAndCache() {
    QTemporaryDir directory;
    QJsonObject model{{"path", "modelo.gguf"}, {"n_ctx", 2048}, {"kv_type_v", "turbo3"}};
    QFile file(directory.filePath("config.json")); QVERIFY(file.open(QIODevice::WriteOnly));
    file.write(QJsonDocument(QJsonObject{{"version", 1}, {"model", model}}).toJson()); file.close();
    QProcessEnvironment env; env.insert("GENESYS_HOME", directory.path());
    EngineSettings settings; QString error;
    QVERIFY(!loadEngineSettings(env, &settings, &error));
    QVERIFY(error.contains("caché"));
    model.insert("kv_type_v", "f16");
    QVERIFY(file.open(QIODevice::WriteOnly | QIODevice::Truncate));
    file.write(QJsonDocument(QJsonObject{{"version", 1}, {"model", model}}).toJson()); file.close();
    QFile mode(directory.filePath("backend")); QVERIFY(mode.open(QIODevice::WriteOnly)); mode.write("cuda\n"); mode.close();
    QVERIFY2(loadEngineSettings(env, &settings, &error), qPrintable(error));
    QCOMPARE(settings.gpuLayers, 999);
}

void EngineSettingsTest::overrideIsIndependentAndValidated() {
    QProcessEnvironment env; env.insert("GENESYS_CPP_MODEL", "/tmp/modelo.gguf");
    env.insert("GENESYS_CPP_CONTEXT", "1024");
    EngineSettings settings; QString error;
    QVERIFY(loadEngineSettings(env, &settings, &error));
    QCOMPARE(settings.context, 1024);
    env.insert("GENESYS_CPP_CONTEXT", "999999");
    QVERIFY(!loadEngineSettings(env, &settings, &error));
    env.insert("GENESYS_CPP_CONTEXT", "1024");
    env.insert("GENESYS_N_GPU_LAYERS", "3");
    QVERIFY(loadEngineSettings(env, &settings, &error));
    QCOMPARE(settings.gpuLayers, 3);
}

QTEST_GUILESS_MAIN(EngineSettingsTest)
#include "engine_settings_test.moc"
