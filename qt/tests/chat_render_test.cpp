#define main julia_preview_entrypoint
#include "../src/main.cpp"
#undef main

#include <QTemporaryDir>
#include <QTimer>
#include <QtTest>

class ChatRenderTest : public QObject {
    Q_OBJECT
private slots:
    void rendersPersistedImageAndCode();
    void rejectedModelProposalDoesNotWrite();
    void composerHandlesEnterAndShiftEnter();
    void indexesSelectedProjectFromChat();
};

void ChatRenderTest::rendersPersistedImageAndCode() {
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    qputenv("JULIA_QT_HOME", directory.path().toUtf8());
    qputenv("JULIA_BACKEND", "/bin/cat");
    Conversations store(directory.filePath("conversations"));
    QVERIFY(store.load());
    QVERIFY(store.create("Prueba"));
    QImage image(2, 2, QImage::Format_RGB32); image.fill(Qt::red);
    QByteArray bytes;
    QBuffer buffer(&bytes); QVERIFY(buffer.open(QIODevice::WriteOnly));
    QVERIFY(image.save(&buffer, "PNG"));
    const auto id = QUuid::createUuid().toString(QUuid::WithoutBraces);
    const QJsonArray blocks{QJsonObject{{"type", "code"}, {"language", "cpp"}, {"text", "int x = 1;"}},
                            QJsonObject{{"type", "image"}, {"id", id}, {"data", QString::fromLatin1(bytes.toBase64())}}};
    QVERIFY(store.appendBlocks("user", "[Imagen]", blocks));
    ChatWindow window;
    const auto browser = window.findChild<QTextBrowser *>();
    QVERIFY(browser);
    QVERIFY(browser->toHtml().contains("int x = 1;"));
    QVERIFY(browser->toHtml().contains("julia-image:" + id));
    QVERIFY(!browser->document()->resource(QTextDocument::ImageResource, QUrl("julia-image:" + id)).isNull());
}

void ChatRenderTest::indexesSelectedProjectFromChat() {
    QTemporaryDir directory;
    const auto project = directory.filePath("proyecto"); QVERIFY(QDir().mkdir(project));
    QFile script(directory.filePath("backend")); QVERIFY(script.open(QIODevice::WriteOnly));
    script.write("#!/bin/sh\nprintf '{\"type\":\"ready\",\"engine\":\"julia-cpp\",\"text\":\"Listo\"}\\n'\nwhile IFS= read -r line; do case \"$line\" in *'\"action\":\"project\"'*) printf '{\"type\":\"done\",\"text\":\"Indexación terminada\"}\\n';; *quit*) break;; esac; done\n");
    script.close(); QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    qputenv("JULIA_QT_HOME", directory.filePath("datos").toUtf8());
    qputenv("JULIA_BACKEND", script.fileName().toUtf8());
    ChatWindow window; window.show();
    QPushButton *folder = nullptr, *index = nullptr;
    for (auto *button : window.findChildren<QPushButton *>()) {
        if (button->text() == "Ver carpeta…") folder = button;
        if (button->text() == "Indexar proyecto") index = button;
    }
    QVERIFY(folder && index);
    QTimer chooser;
    connect(&chooser, &QTimer::timeout, &window, [&] {
        for (auto *widget : QApplication::topLevelWidgets()) {
            auto *dialog = qobject_cast<QFileDialog *>(widget);
            if (dialog && dialog->isVisible()) { dialog->selectFile(project); QMetaObject::invokeMethod(dialog, "accept"); chooser.stop(); }
        }
    });
    chooser.start(20);
    QTimer::singleShot(2000, &window, [&] {
        for (auto *widget : QApplication::topLevelWidgets())
            if (auto *dialog = qobject_cast<QFileDialog *>(widget); dialog && dialog->isVisible()) dialog->reject();
    });
    QTest::mouseClick(folder, Qt::LeftButton);
    QVERIFY(!chooser.isActive());
    QTRY_VERIFY(index->isEnabled());
    QTest::mouseClick(index, Qt::LeftButton);
    QTRY_VERIFY(window.findChild<QTextBrowser *>()->toPlainText().contains("Indexación terminada"));
}

void ChatRenderTest::composerHandlesEnterAndShiftEnter() {
    MessageEditor editor;
    int submitted = 0;
    editor.sendMessage = [&] { ++submitted; };
    editor.show();
    QTest::keyClick(&editor, Qt::Key_Return, Qt::ShiftModifier);
    QCOMPARE(editor.toPlainText(), QString("\n"));
    QTest::keyClick(&editor, Qt::Key_Return);
    QCOMPARE(submitted, 1);
    QCOMPARE(editor.toPlainText(), QString("\n"));
}

void ChatRenderTest::rejectedModelProposalDoesNotWrite() {
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    const auto project = directory.filePath("project");
    QVERIFY(QDir().mkdir(project));
    QFile script(directory.filePath("backend")); QVERIFY(script.open(QIODevice::WriteOnly));
    script.write("#!/usr/bin/python3\nimport json,sys\nprint(json.dumps({'type':'ready','text':'Motor simulado listo'}),flush=True)\nfor line in sys.stdin:\n r=json.loads(line)\n if r.get('action')=='quit': break\n if r.get('action')=='plan': print(json.dumps({'type':'plan','id':r['id'],'text':json.dumps({'tool':'fs.create','args':{'path':'salida.txt','content':'contenido'}})}),flush=True)\n");
    script.close(); QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    qputenv("JULIA_QT_HOME", directory.filePath("data").toUtf8());
    qputenv("JULIA_BACKEND", script.fileName().toUtf8());
    QApplication::setAttribute(Qt::AA_DontUseNativeDialogs);
    ChatWindow window; window.show();
    QPushButton *folder = nullptr, *agent = nullptr, *send = nullptr;
    for (auto *button : window.findChildren<QPushButton *>()) {
        if (button->text() == "Ver carpeta…") folder = button;
        if (button->text() == "Modo herramientas") agent = button;
        if (button->text() == "Enviar") send = button;
    }
    QVERIFY(folder && agent && send);
    QTimer chooser;
    connect(&chooser, &QTimer::timeout, &window, [&] {
        for (auto *widget : QApplication::topLevelWidgets()) {
            auto *dialog = qobject_cast<QFileDialog *>(widget);
            if (dialog && dialog->isVisible()) { dialog->selectFile(project); QMetaObject::invokeMethod(dialog, "accept"); chooser.stop(); }
        }
    });
    chooser.start(20);
    QTimer::singleShot(2000, &window, [&] {
        for (auto *widget : QApplication::topLevelWidgets()) {
            if (auto *dialog = qobject_cast<QFileDialog *>(widget); dialog && dialog->isVisible()) dialog->reject();
        }
    });
    QTest::mouseClick(folder, Qt::LeftButton);
    QVERIFY(!chooser.isActive());
    QTRY_VERIFY(window.findChild<QLabel *>("status")->text().contains("Motor simulado listo"));
    QTest::mouseClick(agent, Qt::LeftButton);
    window.findChild<QPlainTextEdit *>()->setPlainText("Crea salida.txt");
    QTimer deny;
    bool sawConfirmation = false;
    connect(&deny, &QTimer::timeout, &window, [&] {
        for (auto *widget : QApplication::topLevelWidgets()) {
            auto *dialog = qobject_cast<QMessageBox *>(widget);
            if (dialog && dialog->isVisible() && dialog->windowTitle() == "Confirmar herramienta") {
                sawConfirmation = true;
                dialog->button(QMessageBox::No)->click();
                deny.stop();
            }
        }
    });
    deny.start(20);
    QTest::mouseClick(send, Qt::LeftButton);
    QTRY_VERIFY(sawConfirmation);
    QVERIFY(!QFile::exists(QDir(project).filePath("salida.txt")));
    QVERIFY(window.findChild<QTextBrowser *>()->toPlainText().contains("cancelada"));
}

QTEST_MAIN(ChatRenderTest)
#include "chat_render_test.moc"
