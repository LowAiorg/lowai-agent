#include "model_dialog.h"

#include <QComboBox>
#include <QFile>
#include <QFileInfo>
#include <QPushButton>
#include <QSignalSpy>
#include <QTemporaryDir>
#include <QtTest>

class ModelDialogTest : public QObject {
    Q_OBJECT
private slots:
    void verifiesBeforeSelecting();
    void preselectsInstalledModel();
    void activatesAfterDownload();
    void rejectsUnsafeCatalogId();
    void selectsBackend();
    void confirmsLocalModelWithoutCatalog();
};

void ModelDialogTest::verifiesBeforeSelecting() {
    QTemporaryDir directory;
    const auto modelPath = directory.filePath("modelo.gguf");
    QFile model(modelPath); QVERIFY(model.open(QIODevice::WriteOnly)); model.write("prueba"); model.close();
    QFile script(directory.filePath("gestor")); QVERIFY(script.open(QIODevice::WriteOnly));
    script.write("#!/bin/sh\ncase \" $* \" in *' --list '*) printf '[{\"id\":\"modelo\",\"name\":\"Modelo\",\"description\":\"Prueba\",\"size_mb\":1}]\\n';; *' --verify '*) exit 0;; *) exit 9;; esac\n");
    script.close(); QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    ModelDialog dialog(script.fileName(), directory.path(), true);
    dialog.setCurrentModelPath(modelPath);
    QSignalSpy selected(&dialog, &ModelDialog::modelSelected);
    dialog.show();
    auto *models = dialog.findChild<QComboBox *>("models");
    QVERIFY(models);
    QTRY_COMPARE(models->count(), 1);
    QTRY_VERIFY(models->currentText().contains("en uso"));
    QPushButton *use = nullptr;
    for (auto *button : dialog.findChildren<QPushButton *>()) if (button->text() == "Verificar y usar") use = button;
    QVERIFY(use); QTRY_VERIFY(use->isEnabled());
    QTest::mouseClick(use, Qt::LeftButton);
    QTRY_COMPARE(selected.size(), 1);
    QCOMPARE(selected.first().first().toString(), modelPath);
}

void ModelDialogTest::preselectsInstalledModel() {
    QTemporaryDir directory;
    const auto installedPath = directory.filePath("pequeno.gguf");
    QFile model(installedPath); QVERIFY(model.open(QIODevice::WriteOnly)); model.write("prueba"); model.close();
    QFile script(directory.filePath("gestor")); QVERIFY(script.open(QIODevice::WriteOnly));
    script.write("#!/bin/sh\nprintf '[{\"id\":\"grande\",\"name\":\"Grande\",\"description\":\"No instalado\",\"size_mb\":10},{\"id\":\"pequeno\",\"name\":\"Pequeño\",\"description\":\"Instalado\",\"size_mb\":1}]'\n");
    script.close(); QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    ModelDialog dialog(script.fileName(), directory.path(), true);
    dialog.show();
    auto *models = dialog.findChild<QComboBox *>("models");
    QVERIFY(models);
    QTRY_COMPARE(models->count(), 2);
    QTRY_COMPARE(models->currentData().toString(), QString("pequeno"));
    QVERIFY(models->currentText().contains("instalado"));
}

void ModelDialogTest::activatesAfterDownload() {
    QTemporaryDir directory;
    const auto modelPath = directory.filePath("nuevo.gguf");
    QFile script(directory.filePath("gestor")); QVERIFY(script.open(QIODevice::WriteOnly));
    const auto body = QString(
        "#!/bin/sh\ncase \" $* \" in\n"
        " *' --list '*) printf '[{\"id\":\"nuevo\",\"name\":\"Nuevo\",\"description\":\"Prueba\",\"size_mb\":1}]' ;;\n"
        " *' --verify '*) exit 0 ;;\n"
        " *) : > '%1'; exit 0 ;;\nesac\n").arg(modelPath);
    script.write(body.toUtf8());
    script.close(); QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    ModelDialog dialog(script.fileName(), directory.path(), true);
    QSignalSpy selected(&dialog, &ModelDialog::modelSelected);
    dialog.show();
    auto *models = dialog.findChild<QComboBox *>("models");
    QVERIFY(models);
    QTRY_COMPARE(models->count(), 1);
    QPushButton *download = nullptr;
    for (auto *button : dialog.findChildren<QPushButton *>())
        if (button->text() == "Descargar") download = button;
    QVERIFY(download); QTRY_VERIFY(download->isEnabled());
    QTest::mouseClick(download, Qt::LeftButton);
    QTRY_COMPARE(selected.size(), 1);
    QCOMPARE(selected.first().first().toString(), QFileInfo(modelPath).absoluteFilePath());
}

void ModelDialogTest::rejectsUnsafeCatalogId() {
    QTemporaryDir directory;
    QFile script(directory.filePath("gestor")); QVERIFY(script.open(QIODevice::WriteOnly));
    script.write("#!/bin/sh\nprintf '[{\"id\":\"../afuera\",\"name\":\"Malo\"}]\\n'\n");
    script.close(); QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    ModelDialog dialog(script.fileName(), directory.path(), true);
    dialog.show();
    QTest::qWait(300);
    auto *models = dialog.findChild<QComboBox *>("models");
    QVERIFY(models);
    QCOMPARE(models->count(), 0);
}

void ModelDialogTest::selectsBackend() {
    QTemporaryDir directory;
    QFile script(directory.filePath("gestor")); QVERIFY(script.open(QIODevice::WriteOnly));
    script.write("#!/bin/sh\nprintf '[]\\n'\n");
    script.close(); QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    ModelDialog dialog(script.fileName(), directory.path(), true, "opencl_gen9");
    auto *backend = dialog.findChild<QComboBox *>("backend");
    QVERIFY(backend);
    QCOMPARE(dialog.selectedBackend(), QString("opencl_gen9"));
    const int cpu = backend->findData("cpu");
    QVERIFY(cpu >= 0);
    backend->setCurrentIndex(cpu);
    QCOMPARE(dialog.selectedBackend(), QString("cpu"));
}

void ModelDialogTest::confirmsLocalModelWithoutCatalog() {
    QTemporaryDir directory;
    QFile model(directory.filePath("personalizado.gguf"));
    QVERIFY(model.open(QIODevice::WriteOnly));
    model.write("GGUFdatos");
    model.close();
    QFile script(directory.filePath("gestor"));
    QVERIFY(script.open(QIODevice::WriteOnly));
    script.write("#!/bin/sh\nprintf '[]\\n'\n");
    script.close();
    QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    ModelDialog dialog(script.fileName(), directory.path(), true);
    QSignalSpy selected(&dialog, &ModelDialog::modelSelected);
    dialog.show();
    auto *models = dialog.findChild<QComboBox *>("models");
    QVERIFY(models);
    QTRY_COMPARE(models->count(), 1);
    QVERIFY(models->currentText().contains("personalizado"));
    auto *confirm = dialog.findChild<QPushButton *>("confirm-model");
    QVERIFY(confirm);
    QCOMPARE(confirm->text(), QString("Confirmar modelo"));
    QTRY_VERIFY(confirm->isEnabled());
    QTest::mouseClick(confirm, Qt::LeftButton);
    QTRY_COMPARE(selected.size(), 1);
    QCOMPARE(selected.first().first().toString(), QFileInfo(directory.filePath("personalizado.gguf")).absoluteFilePath());
    QCOMPARE(dialog.result(), int(QDialog::Accepted));
}

QTEST_MAIN(ModelDialogTest)
#include "model_dialog_test.moc"