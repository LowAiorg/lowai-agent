#include "model_dialog.h"

#include <QComboBox>
#include <QFile>
#include <QPushButton>
#include <QSignalSpy>
#include <QTemporaryDir>
#include <QtTest>

class ModelDialogTest : public QObject {
    Q_OBJECT
private slots:
    void verifiesBeforeSelecting();
    void rejectsUnsafeCatalogId();
};

void ModelDialogTest::verifiesBeforeSelecting() {
    QTemporaryDir directory;
    const auto modelPath = directory.filePath("modelo.gguf");
    QFile model(modelPath); QVERIFY(model.open(QIODevice::WriteOnly)); model.write("prueba"); model.close();
    QFile script(directory.filePath("gestor")); QVERIFY(script.open(QIODevice::WriteOnly));
    script.write("#!/bin/sh\ncase \" $* \" in *' --list '*) printf '[{\"id\":\"modelo\",\"name\":\"Modelo\",\"description\":\"Prueba\",\"size_mb\":1}]\\n';; *' --verify '*) exit 0;; *) exit 9;; esac\n");
    script.close(); QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    ModelDialog dialog(script.fileName(), directory.path(), true);
    QSignalSpy selected(&dialog, &ModelDialog::modelSelected);
    dialog.show();
    QTRY_COMPARE(dialog.findChild<QComboBox *>()->count(), 1);
    QPushButton *use = nullptr;
    for (auto *button : dialog.findChildren<QPushButton *>()) if (button->text() == "Verificar y usar") use = button;
    QVERIFY(use); QTRY_VERIFY(use->isEnabled());
    QTest::mouseClick(use, Qt::LeftButton);
    QTRY_COMPARE(selected.size(), 1);
    QCOMPARE(selected.first().first().toString(), modelPath);
}

void ModelDialogTest::rejectsUnsafeCatalogId() {
    QTemporaryDir directory;
    QFile script(directory.filePath("gestor")); QVERIFY(script.open(QIODevice::WriteOnly));
    script.write("#!/bin/sh\nprintf '[{\"id\":\"../afuera\",\"name\":\"Malo\"}]\\n'\n");
    script.close(); QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    ModelDialog dialog(script.fileName(), directory.path(), true);
    dialog.show();
    QTest::qWait(300);
    QCOMPARE(dialog.findChild<QComboBox *>()->count(), 0);
}

QTEST_MAIN(ModelDialogTest)
#include "model_dialog_test.moc"
