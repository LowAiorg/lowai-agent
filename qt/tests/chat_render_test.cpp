#define main genesys_da_preview_entrypoint
#include "../src/main.cpp"
#undef main

#ifdef GENESYS_UI_MV2
#include "mv2_preflight.h"
#endif
#include <QTemporaryDir>
#include <QTimer>
#include <QHelpEvent>
#include <QToolTip>
#include <QtTest>

class ChatRenderTest : public QObject {
    Q_OBJECT
private slots:
    void initTestCase();
    void selectsBundledEngineByDefault();
    void selectsInferenceDevice();
    void menuHelp();
    void rendersPersistedImageAndCode();
    void togglesPersistedThinking();
    void classifiesReplyAvatars();
#ifdef GENESYS_UI_MV2
    void exportsVisibleConversationToMv2();
    void exposesMemvidMemoryActions();
    void runsSlashCommandsAndMemvid();
#endif
    void switchesModelFromSlashCommand();
    void rejectedModelProposalDoesNotWrite();
    void composerHandlesEnterAndShiftEnter();
    void displaysRecallMetrics();
    void distinguishesReasoningFromVisibleAnswer();
    void persistsMemoryFromAnswer();
    void forgetsConversationMemory();
    void sharesMemoryAcrossConversations();
    void indexesSelectedProjectFromChat();
};

void ChatRenderTest::initTestCase() {
    qputenv("GENESYS_AUTO_MODEL", "0");
}

void ChatRenderTest::selectsBundledEngineByDefault() {
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    qputenv("GENESYS_QT_HOME", directory.path().toUtf8());
    qputenv("GENESYS_HOME", directory.path().toUtf8());
    qunsetenv("GENESYS_CPP_MODEL");
    qunsetenv("GENESYS_BACKEND");
    qunsetenv("GENESYS_ENGINE");

    auto checkEngine = [](const QString &expected) {
        ChatWindow window;
        auto *menu = window.findChild<QMenu *>("inference-engine-menu");
        QVERIFY(menu);
        QCOMPARE(menu->actions().size(), 2);
        QStringList selected;
        for (auto *action : menu->actions())
            if (action->isChecked()) selected.append(action->data().toString());
        QCOMPARE(selected, QStringList{expected});
        // Missing weights must leave the user able to choose another engine.
        QTRY_VERIFY_WITH_TIMEOUT(menu->isEnabled(), 5000);
    };
    checkEngine("inference-engine");
    QSettings saved(directory.filePath("settings.ini"), QSettings::IniFormat);
    saved.setValue("engine/implementation", "llama.cpp");
    saved.sync();
    checkEngine("llama.cpp");
    qputenv("GENESYS_ENGINE", "inference-engine");
    checkEngine("inference-engine");
    qunsetenv("GENESYS_ENGINE");
}

void ChatRenderTest::selectsInferenceDevice() {
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    qputenv("GENESYS_QT_HOME", directory.path().toUtf8());
    qputenv("GENESYS_BACKEND", "/bin/cat");
    qunsetenv("GENESYS_ENGINE");
    QSettings saved(directory.filePath("settings.ini"), QSettings::IniFormat);
    saved.setValue("engine/backend", "opencl_gen9");
    saved.sync();
    ChatWindow window;
    auto *menu = window.findChild<QMenu *>("inference-device-menu");
    QVERIFY(menu);
    QCOMPARE(menu->actions().size(), 3);
    QStringList selected;
    for (auto *action : menu->actions())
        if (action->isChecked()) selected.append(action->data().toString());
    QCOMPARE(selected, QStringList{"opencl_gen9"});
    QVERIFY(window.findChild<QAction *>("backend-cpu"));
    QVERIFY(window.findChild<QAction *>("backend-opencl"));
    QVERIFY(window.findChild<QAction *>("backend-auto"));
    qunsetenv("GENESYS_BACKEND");
}

void ChatRenderTest::menuHelp() {
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    qputenv("GENESYS_QT_HOME", directory.path().toUtf8());
    qputenv("GENESYS_BACKEND", "/bin/cat");
    ChatWindow window;
    qunsetenv("GENESYS_BACKEND");
    window.show();
    QVERIFY(QTest::qWaitForWindowActive(&window));
    auto *bar = window.findChild<QMenuBar *>();
    QVERIFY(bar);
    for (auto *title : bar->actions()) {
        const auto pos = bar->actionGeometry(title).center();
        QHelpEvent tooltip(QEvent::ToolTip, pos, bar->mapToGlobal(pos));
        QApplication::sendEvent(bar, &tooltip);
        QCOMPARE(QToolTip::text(), title->toolTip());
    }
    QToolTip::hideText();
    auto *devices = bar->findChild<QMenu *>("inference-device-menu");
    auto *engines = bar->findChild<QMenu *>("inference-engine-menu");
    QVERIFY(devices && engines);
    QCOMPARE(devices->parentWidget(), engines->parentWidget());
    for (auto *menu : bar->findChildren<QMenu *>()) {
        QVERIFY(menu->toolTipsVisible());
        for (auto *action : menu->actions()) {
            if (action->isSeparator()) continue;
            QVERIFY2(!action->toolTip().isEmpty() && action->toolTip() != action->text().remove('&'),
                     qPrintable(action->text()));
        }
    }
    auto *guide = bar->findChild<QAction *>("quick-help");
    auto *about = bar->findChild<QAction *>("about-genesys-da");
    QVERIFY(guide && about);
    auto *help = qobject_cast<QMenu *>(guide->parent());
    QVERIFY(help);
    help->popup(window.mapToGlobal(QPoint(20, 30)));
    const auto point = help->actionGeometry(guide).center();
    QTest::mouseMove(help, point);
    QHelpEvent hover(QEvent::ToolTip, point, help->mapToGlobal(point));
    QApplication::sendEvent(help, &hover);
    QCOMPARE(QToolTip::text(), guide->toolTip());
    QToolTip::hideText();
    help->hide();
    QTest::keyClick(&window, Qt::Key_F1);
    QTRY_VERIFY(window.findChild<QDialog *>("help-dialog"));
    auto *helpDialog = window.findChild<QDialog *>("help-dialog");
    QVERIFY(helpDialog);
    auto *helpBrowser = helpDialog->findChild<QTextBrowser *>("help-browser");
    QVERIFY(helpBrowser);
    const auto helpText = helpBrowser->toPlainText();
    QVERIFY(helpText.contains("Motor → Modelos"));
    QVERIFY(helpText.contains("Confirmar modelo"));
    QVERIFY(helpText.contains("/learn"));
    QVERIFY(helpText.contains("Memvid"));
    QVERIFY(helpText.contains("Solución de problemas"));
    QVERIFY(helpText.contains("Ejemplos de uso"));
    for (const auto *command : {"/learn", "/download-books", "/buscar", "/search", "/reindex",
                                "/memoria", "/lenguajes", "/modelos", "/modelo", "/nueva",
                                "/limpiar", "/renombrar", "/historial", "/olvidar", "/compartir",
                                "/proyecto", "/indexar", "/voz", "/razonamiento", "/exportar",
                                "/config", "/estado", "/salir"}) {
        QVERIFY2(helpText.contains(command), command);
    }
    for (const auto *example : {"/learn py 2", "/learn C 3", "/buscar diccionario en Python",
                                "/modelo qwen2.5-coder-0.5b", "/modelo /home/usuario/modelos/llama-3.2-1b.gguf",
                                "/renombrar Curso de Python", "/proyecto /home/usuario/proyecto",
                                "/compartir off", "/voz off", "/razonamiento off", "/salir"}) {
        QVERIFY2(helpText.contains(example), example);
    }
    helpDialog->close();
    QTRY_VERIFY(!window.findChild<QDialog *>("help-dialog"));
    about->trigger();
    auto *aboutDialog = window.findChild<QMessageBox *>();
    QVERIFY(aboutDialog);
    QVERIFY(aboutDialog->text().contains(QString("Versión %1").arg(GENESYS_VERSION)));
    aboutDialog->close();
}

void ChatRenderTest::rendersPersistedImageAndCode() {
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    qputenv("GENESYS_QT_HOME", directory.path().toUtf8());
    qputenv("GENESYS_BACKEND", "/bin/cat");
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
    QVERIFY(browser->toHtml().contains("genesys-da-image:" + id));
    QVERIFY(!browser->document()->resource(QTextDocument::ImageResource, QUrl("genesys-da-image:" + id)).isNull());
}

void ChatRenderTest::togglesPersistedThinking() {
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    qputenv("GENESYS_QT_HOME", directory.path().toUtf8());
    qputenv("GENESYS_BACKEND", "/bin/cat");
    Conversations store(directory.filePath("conversations"));
    QVERIFY(store.load());
    QVERIFY(store.create("Prueba"));
    QJsonArray blocks{QJsonObject{{"type", "thinking"}, {"text", "Texto <literal>"}},
                      QJsonObject{{"type", "text"}, {"text", "Respuesta visible"}}};
    QVERIFY(store.appendBlocks("assistant", "Respuesta visible", blocks));

    ChatWindow window;
    auto *browser = window.findChild<QTextBrowser *>();
    QVERIFY(browser);
    QVERIFY(browser->toPlainText().contains("Respuesta visible"));
    QVERIFY(browser->toHtml().contains(":/genesys-da/found"));
    QVERIFY(!QPixmap(":/genesys-da/found").isNull());
    QVERIFY(!browser->document()->resource(QTextDocument::ImageResource, QUrl(":/genesys-da/found")).isNull());
    QVERIFY(!QPixmap(":/genesys-da/welcome").isNull());
    QVERIFY(!browser->toPlainText().contains("Texto <literal>"));
    const auto link = browser->document()->find("Mostrar razonamiento");
    QVERIFY(link.charFormat().isAnchor());
    const QUrl url(link.charFormat().anchorHref());
    emit browser->anchorClicked(url);
    QVERIFY(browser->toPlainText().contains("Texto <literal>"));
    emit browser->anchorClicked(url);
    QVERIFY(!browser->toPlainText().contains("Texto <literal>"));
}

void ChatRenderTest::classifiesReplyAvatars() {
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    qputenv("GENESYS_QT_HOME", directory.path().toUtf8());
    qputenv("GENESYS_BACKEND", "/bin/cat");
    Conversations store(directory.filePath("conversations"));
    QVERIFY(store.load());
    QVERIFY(store.create("Prueba"));
    QVERIFY(store.append("assistant", "La respuesta correcta es 42."));
    QVERIFY(store.append("assistant", "No encontré información sobre ese tema."));
    QVERIFY(store.append("assistant", "No puedo ayudarte con eso."));

    ChatWindow window;
    auto *browser = window.findChild<QTextBrowser *>();
    QVERIFY(browser);
    const auto html = browser->toHtml();
    QVERIFY(html.contains(":/genesys-da/found"));
    QVERIFY(html.contains(":/genesys-da/not-found"));
    QVERIFY(html.contains(":/genesys-da/refusing"));
    for (const auto *asset : {"found", "waiting", "thinking", "not-found", "refusing"})
        QVERIFY2(!QPixmap(QString(":/genesys-da/") + asset).isNull(), asset);
}

#ifdef GENESYS_UI_MV2
void ChatRenderTest::exposesMemvidMemoryActions() {
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    qputenv("GENESYS_QT_HOME", directory.path().toUtf8());
    qputenv("GENESYS_BACKEND", "/bin/cat");
    qunsetenv("GENESYS_ENGINE");
    ChatWindow window;
    for (const auto *name : {"learn-books", "search-memvid", "reindex-memvid"}) {
        auto *action = window.findChild<QAction *>(name);
        QVERIFY2(action, name);
        QVERIFY2(action->isEnabled(), name);
    }
    qunsetenv("GENESYS_BACKEND");
}

void ChatRenderTest::exportsVisibleConversationToMv2() {
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    qputenv("GENESYS_QT_HOME", directory.path().toUtf8());
    qputenv("GENESYS_BACKEND", "/bin/cat");
    Conversations store(directory.filePath("conversations"));
    QVERIFY(store.load());
    QVERIFY(store.create("Prueba"));
    QVERIFY(store.appendBlocks("assistant", "Respuesta visible",
                               {QJsonObject{{"type", "thinking"}, {"text", "razonamiento privado"}}}));
    const QJsonObject memory{{"cat", QJsonObject{{"value", "Luna"},
                                                 {"updated", "2026-12-12T10:00:00.000Z"}}}};
    QVERIFY(store.setMemory(memory));
    QVERIFY(store.forgetMemory({"dog"}));
    const auto originalId = store.active().value("id").toString();
    QApplication::setAttribute(Qt::AA_DontUseNativeDialogs);
    ChatWindow window;
    window.show();
    auto *action = window.findChild<QAction *>("export-mv2");
    QVERIFY(action && action->isEnabled());
    const auto target = directory.filePath("memoria");
    QTimer deadline;
    deadline.setSingleShot(true);
    connect(&deadline, &QTimer::timeout, &window, [] {
        if (auto *dialog = qobject_cast<QDialog *>(QApplication::activeModalWidget())) dialog->reject();
    });
    QTimer chooser;
    connect(&chooser, &QTimer::timeout, &window, [&] {
        auto *dialog = qobject_cast<QFileDialog *>(QApplication::activeModalWidget());
        if (!dialog) return;
        chooser.stop();
        deadline.stop();
        const QFileInfo info(target);
        dialog->setDirectory(info.absolutePath());
        if (auto *edit = dialog->findChild<QLineEdit *>("fileNameEdit")) edit->setText(info.fileName());
        QMetaObject::invokeMethod(dialog, "accept", Qt::QueuedConnection);
    });
    deadline.start(2000);
    chooser.start(20);
    action->trigger();

    const auto report = inspectMv2Memory(target, true);
    QVERIFY2(report.value("ok").toBool(), qPrintable(QString::fromUtf8(QJsonDocument(report).toJson())));
    const auto segment = report.value("segmentos").toArray().last().toObject();
    const auto exported = segment.value("frames").toArray().first().toObject();
    const auto data = QByteArray::fromBase64(exported.value("contenido_base64").toString().toLatin1());
    QVERIFY(data.contains("Respuesta visible"));
    QVERIFY(!data.contains("razonamiento privado"));
    QCOMPARE(QJsonDocument::fromJson(data).object().value("title").toString(), QString("Prueba"));

    auto *resume = window.findChild<QAction *>("import-mv2");
    QVERIFY(resume && resume->isEnabled());
    QTimer selectMemory;
    connect(&selectMemory, &QTimer::timeout, &window, [&] {
        auto *modal = QApplication::activeModalWidget();
        if (auto *file = qobject_cast<QFileDialog *>(modal)) {
            const QFileInfo info(target);
            file->setDirectory(file->fileMode() == QFileDialog::Directory ? target : info.absolutePath());
            file->selectFile(file->fileMode() == QFileDialog::Directory ? QString() : info.fileName());
            QMetaObject::invokeMethod(file, "accept", Qt::QueuedConnection);
        } else if (auto *choice = qobject_cast<QInputDialog *>(modal)) {
            selectMemory.stop();
            deadline.stop();
            choice->accept();
        }
    });
    deadline.start(3000);
    selectMemory.start(20);
    resume->trigger();
    Conversations restored(directory.filePath("conversations"));
    QVERIFY(restored.load());
    QCOMPARE(restored.list().size(), 2);
    QString importedId;
    for (const auto &item : restored.list())
        if (item.value("id").toString() != originalId) importedId = item.value("id").toString();
    QVERIFY(!importedId.isEmpty());
    QVERIFY(restored.select(importedId));
    QCOMPARE(restored.memory().value("cat").toObject().value("value").toString(), QString("Luna"));
    QVERIFY(!restored.memoryForget().value("dog").toString().isEmpty());
    QVERIFY(window.findChild<QTextBrowser *>()->toPlainText().contains("Respuesta visible"));
}
#endif

void ChatRenderTest::indexesSelectedProjectFromChat() {
    QTemporaryDir directory;
    const auto project = directory.filePath("proyecto"); QVERIFY(QDir().mkdir(project));
    QFile script(directory.filePath("backend")); QVERIFY(script.open(QIODevice::WriteOnly));
    script.write("#!/bin/sh\nprintf '{\"type\":\"ready\",\"engine\":\"genesys-da-cpp\",\"text\":\"Listo\"}\\n'\nwhile IFS= read -r line; do case \"$line\" in *'\"action\":\"project\"'*) printf '{\"type\":\"done\",\"text\":\"Indexación terminada\"}\\n';; *quit*) break;; esac; done\n");
    script.close(); QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    qputenv("GENESYS_QT_HOME", directory.filePath("datos").toUtf8());
    qputenv("GENESYS_BACKEND", script.fileName().toUtf8());
    ChatWindow window; window.show();
    auto *folder = window.findChild<QAction *>("select-project");
    auto *index = window.findChild<QAction *>("index-project");
    QVERIFY(folder && index);
    QTimer chooser;
    connect(&chooser, &QTimer::timeout, &window, [&] {
        for (auto *widget : QApplication::topLevelWidgets()) {
            auto *dialog = qobject_cast<QFileDialog *>(widget);
            if (dialog && dialog->isVisible()) { dialog->selectFile(project); QMetaObject::invokeMethod(dialog, "accept", Qt::QueuedConnection); chooser.stop(); }
        }
    });
    chooser.start(20);
    QTimer::singleShot(2000, &window, [&] {
        for (auto *widget : QApplication::topLevelWidgets())
            if (auto *dialog = qobject_cast<QFileDialog *>(widget); dialog && dialog->isVisible()) dialog->reject();
    });
    folder->trigger();
    QVERIFY(!chooser.isActive());
    QTRY_VERIFY(index->isEnabled());
    index->trigger();
    QTRY_VERIFY(window.findChild<QTextBrowser *>()->toPlainText().contains("Indexación terminada"));
}

void ChatRenderTest::displaysRecallMetrics() {
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    QFile script(directory.filePath("engine"));
    QVERIFY(script.open(QIODevice::WriteOnly));
    script.write(R"SH(#!/bin/sh
echo '{"type":"ready"}'
while read -r line; do
    case "$line" in
      *'"action":"chat"'*)
        echo '{"type":"delta","text":"Tu gato se llama Luna."}'
        echo '{"type":"answer","text":"Tu gato se llama Luna.","source":"conversation_memory","generated_tokens":0}'
        ;;
      *quit*) break ;;
    esac
done
)SH");
    script.close();
    QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    qputenv("GENESYS_QT_HOME", directory.filePath("data").toUtf8());
    qputenv("GENESYS_BACKEND", script.fileName().toUtf8());
    ChatWindow window;
    auto *input = window.findChild<QPlainTextEdit *>();
    auto *send = window.findChild<QPushButton *>("send");
    auto *metrics = window.findChild<QLabel *>("metrics");
    QVERIFY(input && send && metrics);
    input->setPlainText("¿Cómo se llama mi gato?");
    QTRY_VERIFY(send->isEnabled());
    send->click();
    QTRY_VERIFY(metrics->text().contains("0 tokens generados"));
    QVERIFY(metrics->text().startsWith("Total "));
    QVERIFY(metrics->text().contains("primera respuesta"));
    QVERIFY(window.findChild<QTextBrowser *>()->toPlainText().contains("Luna"));
}

void ChatRenderTest::distinguishesReasoningFromVisibleAnswer() {
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    QFile script(directory.filePath("engine"));
    QVERIFY(script.open(QIODevice::WriteOnly));
    script.write(R"SH(#!/bin/sh
echo '{"type":"ready"}'
while read -r line; do
    case "$line" in
      *'"action":"chat"'*)
        echo '{"type":"delta","text":"<think>razonando"}'
        sleep 2
        echo '{"type":"answer","text":"<think>razonando","prompt_tokens":1024,"cached_tokens":900,"prefill_seconds":0.2,"generated_tokens":2,"generation_seconds":0.5,"finish_reason":"length"}'
        ;;
      *quit*) break ;;
    esac
done
)SH");
    script.close();
    QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    qputenv("GENESYS_QT_HOME", directory.filePath("data").toUtf8());
    qputenv("GENESYS_BACKEND", script.fileName().toUtf8());
    ChatWindow window;
    auto *input = window.findChild<QPlainTextEdit *>();
    auto *send = window.findChild<QPushButton *>("send");
    auto *metrics = window.findChild<QLabel *>("metrics");
    QVERIFY(input && send && metrics);
    auto *chat = window.findChild<QTextBrowser *>("history");
    QVERIFY(chat);
    window.resize(440, 640);
    window.show();
    input->setPlainText("Hola");
    QTRY_VERIFY(send->isEnabled());
    send->click();
    QTRY_VERIFY(chat->toPlainText().contains("razonando"));
    QVERIFY(chat->toPlainText().contains("Ocultar razonamiento"));
    for (int i = 0; i < 4; ++i)
        QVERIFY(!chat->document()->resource(QTextDocument::ImageResource,
            QUrl(QString("genesys-da-state:%1").arg(i))).isNull());
    QTRY_VERIFY(chat->toHtml().contains("genesys-da-state:1"));
    emit chat->anchorClicked(QUrl("genesys-da-live:thinking"));
    QVERIFY(!chat->toPlainText().contains("razonando"));
    QTRY_VERIFY(metrics->text().contains("sin respuesta visible"));
    QVERIFY(!chat->toHtml().contains("genesys-da-state:"));
    QVERIFY(metrics->text().contains("2 tokens generados"));
    for (int width : {440, 900, 520}) {
        window.resize(width, 640);
        QCoreApplication::processEvents();
        QVERIFY(metrics->height() >= metrics->heightForWidth(metrics->width()));
    }
    QVERIFY(!metrics->text().contains("primera respuesta"));
    QVERIFY(metrics->text().contains("límite de tokens alcanzado"));
}

void ChatRenderTest::persistsMemoryFromAnswer() {
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    QFile script(directory.filePath("engine"));
    QVERIFY(script.open(QIODevice::WriteOnly));
    script.write(R"SH(#!/bin/sh
echo '{"type":"ready"}'
while read -r line; do
    case "$line" in
      *'"action":"chat"'*)
        echo '{"type":"delta","text":"Hola."}'
        echo '{"type":"answer","text":"Hola.","memory":{"cat":{"value":"Luna","updated":"2026-12-12T10:00:00.000Z"}}}'
        ;;
      *quit*) break ;;
    esac
done
)SH");
    script.close();
    QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    qputenv("GENESYS_QT_HOME", directory.filePath("data").toUtf8());
    qputenv("GENESYS_BACKEND", script.fileName().toUtf8());
    ChatWindow window;
    auto *input = window.findChild<QPlainTextEdit *>();
    auto *send = window.findChild<QPushButton *>("send");
    QVERIFY(input && send);
    input->setPlainText("Hola");
    QTRY_VERIFY(send->isEnabled());
    send->click();
    QTRY_VERIFY(window.findChild<QTextBrowser *>()->toPlainText().contains("Hola."));
    Conversations restored(directory.filePath("data/conversations"));
    QVERIFY(restored.load());
    QVERIFY(restored.select(restored.list().first().value("id").toString()));
    QCOMPARE(restored.memory().value("cat").toObject().value("value").toString(), QString("Luna"));
    QCOMPARE(restored.memory().value("cat").toObject().value("updated").toString(),
             QString("2026-12-12T10:00:00.000Z"));
}

void ChatRenderTest::forgetsConversationMemory() {
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    qputenv("GENESYS_QT_HOME", directory.path().toUtf8());
    qputenv("GENESYS_BACKEND", "/bin/cat");
    Conversations store(directory.filePath("conversations"));
    QVERIFY(store.load());
    QVERIFY(store.create("Prueba"));
    const auto id = store.active().value("id").toString();
    const QJsonObject memory{{"cat", QJsonObject{{"value", "Luna"},
                                                 {"updated", "2026-12-12T10:00:00Z"}}}};
    QVERIFY(store.setMemory(memory));

    ChatWindow window;
    auto *action = window.findChild<QAction *>("forget-memory");
    QVERIFY(action);
    QVERIFY(action->isEnabled());
    QTimer confirm;
    connect(&confirm, &QTimer::timeout, &window, [] {
        auto *dialog = qobject_cast<QMessageBox *>(QApplication::activeModalWidget());
        if (dialog && dialog->button(QMessageBox::Yes)) dialog->button(QMessageBox::Yes)->click();
    });
    confirm.start(20);
    action->trigger();
    confirm.stop();

    Conversations restored(directory.filePath("conversations"));
    QVERIFY(restored.load());
    QVERIFY(restored.select(id));
    QVERIFY(restored.memory().isEmpty());
    QVERIFY(!restored.memoryForget().value("cat").toString().isEmpty());
}

void ChatRenderTest::sharesMemoryAcrossConversations() {
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    const auto data = directory.filePath("data");
    Conversations store(data + "/conversations");
    QVERIFY(store.load());
    QVERIFY(store.create("A"));
    const QJsonObject memory{{"cat", QJsonObject{{"value", "Nube"},
                                                 {"updated", "2026-12-12T10:00:00.000Z"}}}};
    QVERIFY(store.setMemory(memory));
    QVERIFY(store.create("B"));

    QFile script(directory.filePath("engine"));
    QVERIFY(script.open(QIODevice::WriteOnly));
    script.write(R"SH(#!/bin/sh
echo '{"type":"ready"}'
while read -r line; do
    case "$line" in
      *'"action":"chat"'*)
        if printf '%s' "$line" | grep -q '"memory_global"' &&
           printf '%s' "$line" | grep -q 'Nube'; then
            echo '{"type":"answer","text":"Memoria compartida recibida."}'
        else
            echo '{"type":"error","text":"Falta memory_global"}'
        fi
        ;;
      *quit*) break ;;
    esac
done
)SH");
    script.close();
    QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    qputenv("GENESYS_QT_HOME", data.toUtf8());
    qputenv("GENESYS_BACKEND", script.fileName().toUtf8());
    ChatWindow window;
    auto *share = window.findChild<QAction *>("share-memory");
    QVERIFY(share && share->isCheckable());
    share->setChecked(true);
    auto *input = window.findChild<QPlainTextEdit *>();
    auto *send = window.findChild<QPushButton *>("send");
    QVERIFY(input && send);
    input->setPlainText("Hola");
    QTRY_VERIFY(send->isEnabled());
    send->click();
    QTRY_VERIFY(window.findChild<QTextBrowser *>()->toPlainText().contains("Memoria compartida recibida."));
    QSettings saved(data + "/settings.ini", QSettings::IniFormat);
    QVERIFY(saved.value("memory/shared").toBool());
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

#ifdef GENESYS_UI_MV2
void ChatRenderTest::runsSlashCommandsAndMemvid() {
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    QFile script(directory.filePath("memvid"));
    QVERIFY(script.open(QIODevice::WriteOnly));
    script.write(R"SH(#!/bin/sh
mode="$1"
shift
log="${GENESYS_TEST_MEMVID_LOG:-/dev/null}"
printf '%s %s\n' "$mode" "$*" >> "$log"
case "$mode" in
  download-books)
    printf '{"ok":true,"language_key":"python","language_name":"Python","resources_requested":2,"resources_ingested":1,"chunks_indexed":4,"chunks_skipped":0}\n' ;;
  search)
    printf '[{"source":"Python Book","content":"Un diccionario asocia claves con valores.","score":1.0}]\n' ;;
  rebuild)
    printf '{"ok":true,"entries":7}\n' ;;
  languages)
    printf '{"ok":true,"languages":[{"key":"python","name":"Python","resources":3},{"key":"c","name":"C","resources":2}]}\n' ;;
  status)
    printf '{"ok":true,"entries":7,"knowledge_segments":1,"memory_dir":"x"}\n' ;;
  *) echo "unknown $mode" >&2; exit 2 ;;
esac
)SH");
    script.close();
    QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    const auto data = directory.filePath("data");
    const auto log = directory.filePath("memvid.log");
    qputenv("GENESYS_QT_HOME", data.toUtf8());
    qputenv("GENESYS_BACKEND", "/bin/cat");
    qputenv("GENESYS_MEMVID_BIN", script.fileName().toUtf8());
    qputenv("GENESYS_TEST_MEMVID_LOG", log.toUtf8());
    ChatWindow window;
    window.show();
    auto *input = window.findChild<QPlainTextEdit *>();
    auto *send = window.findChild<QPushButton *>("send");
    auto *chat = window.findChild<QTextBrowser *>("history");
    QVERIFY(input && send && chat);
    auto run = [&](const QString &command) {
        input->setPlainText(command);
        QTRY_VERIFY(send->isEnabled());
        send->click();
    };
    run("/learn python 2");
    QTRY_VERIFY_WITH_TIMEOUT(chat->toPlainText().contains("Memvid aprendió de Python"), 5000);
    QVERIFY(chat->toPlainText().contains("4 fragmentos indexados"));
    run("/buscar diccionario");
    QTRY_VERIFY(chat->toPlainText().contains("Un diccionario asocia claves con valores."));
    QVERIFY(chat->toPlainText().contains("Python Book"));
    run("/reindex");
    QTRY_VERIFY(chat->toPlainText().contains("Memoria Memvid reindexada: 7 entradas"));
    run("/memoria");
    QTRY_VERIFY(chat->toPlainText().contains("Entradas en el índice: 7"));
    QVERIFY(chat->toPlainText().contains("Segmentos MV2 de conocimiento: 1"));
    run("/lenguajes");
    QTRY_VERIFY(chat->toPlainText().contains("python — Python"));
    QVERIFY(chat->toPlainText().contains("c — C"));
    run("/comando-desconocido");
    QTRY_VERIFY(chat->toPlainText().contains("Comando desconocido"));
    QFile logFile(log);
    QVERIFY(logFile.open(QIODevice::ReadOnly));
    const auto recorded = QString::fromUtf8(logFile.readAll());
    QVERIFY2(recorded.contains("download-books --language python --limit 2 --memory-dir " + data + "/memvid"),
             qPrintable(recorded));
    QVERIFY(recorded.contains("search --query diccionario --limit 8 --memory-dir " + data + "/memvid"));
    QVERIFY(recorded.contains("rebuild --memory-dir " + data + "/memvid"));
    QVERIFY(recorded.contains("status --memory-dir " + data + "/memvid"));
    QVERIFY(recorded.contains("languages --memory-dir " + data + "/memvid"));
    qunsetenv("GENESYS_MEMVID_BIN");
    qunsetenv("GENESYS_TEST_MEMVID_LOG");
    qunsetenv("GENESYS_BACKEND");
}
#endif

void ChatRenderTest::switchesModelFromSlashCommand() {
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    const auto data = directory.filePath("data");
    QVERIFY(QDir().mkpath(data + "/models"));
    const auto oldModel = data + "/models/viejo.gguf";
    const auto newModel = data + "/models/nuevo.gguf";
    {
        QFile oldFile(oldModel);
        QVERIFY(oldFile.open(QIODevice::WriteOnly));
        oldFile.write("GGUFviejo");
    }
    {
        QFile newFile(newModel);
        QVERIFY(newFile.open(QIODevice::WriteOnly));
        newFile.write("GGUFnuevo");
    }
    QFile script(directory.filePath("engine"));
    QVERIFY(script.open(QIODevice::WriteOnly));
    script.write(R"SH(#!/bin/sh
printf '{"type":"ready","engine":"genesys-da-cpp","text":"%s"}\n' "${GENESYS_CPP_MODEL:-inicial}"
while IFS= read -r line; do case "$line" in *quit*) break;; esac; done
)SH");
    script.close();
    QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    qputenv("GENESYS_QT_HOME", data.toUtf8());
    qputenv("GENESYS_HOME", data.toUtf8());
    qputenv("GENESYS_BACKEND", script.fileName().toUtf8());
    qunsetenv("GENESYS_CPP_MODEL");
    qunsetenv("GENESYS_ENGINE");
    QSettings saved(data + "/settings.ini", QSettings::IniFormat);
    saved.setValue("engine/model", oldModel);
    saved.sync();
    ChatWindow window;
    window.show();
    auto *status = window.findChild<QLabel *>("status");
    auto *input = window.findChild<QPlainTextEdit *>();
    auto *send = window.findChild<QPushButton *>("send");
    auto *chat = window.findChild<QTextBrowser *>("history");
    QVERIFY(status && input && send && chat);
    QTRY_VERIFY_WITH_TIMEOUT(status->text().contains("/viejo.gguf"), 10000);
    input->setPlainText("/modelo nuevo");
    QTRY_VERIFY(send->isEnabled());
    send->click();
    QTRY_VERIFY_WITH_TIMEOUT(status->text().contains("/nuevo.gguf"), 15000);
    QTRY_VERIFY(chat->toPlainText().contains("Cambiando al modelo nuevo"));
    QSettings updated(data + "/settings.ini", QSettings::IniFormat);
    QCOMPARE(QFileInfo(updated.value("engine/model").toString()).absoluteFilePath(),
             QFileInfo(newModel).absoluteFilePath());
    input->setPlainText("/modelos");
    QTRY_VERIFY(send->isEnabled());
    send->click();
    QTRY_VERIFY(chat->toPlainText().contains("Modelos instalados"));
    QVERIFY(chat->toPlainText().contains("● nuevo"));
    QVERIFY(chat->toPlainText().contains("viejo"));
    qunsetenv("GENESYS_BACKEND");
    qunsetenv("GENESYS_HOME");
    qunsetenv("GENESYS_CPP_MODEL");
    qunsetenv("GENESYS_ENGINE");
}

void ChatRenderTest::rejectedModelProposalDoesNotWrite() {
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    const auto project = directory.filePath("project");
    QVERIFY(QDir().mkdir(project));
    QFile script(directory.filePath("backend")); QVERIFY(script.open(QIODevice::WriteOnly));
    script.write("#!/usr/bin/python3\nimport json,sys\nprint(json.dumps({'type':'ready','text':'Motor simulado listo'}),flush=True)\nfor line in sys.stdin:\n r=json.loads(line)\n if r.get('action')=='quit': break\n if r.get('action')=='plan': print(json.dumps({'type':'plan','id':r['id'],'text':json.dumps({'tool':'fs.create','args':{'path':'salida.txt','content':'contenido'}})}),flush=True)\n");
    script.close(); QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    qputenv("GENESYS_QT_HOME", directory.filePath("data").toUtf8());
    qputenv("GENESYS_BACKEND", script.fileName().toUtf8());
    QApplication::setAttribute(Qt::AA_DontUseNativeDialogs);
    ChatWindow window; window.show();
    auto *folder = window.findChild<QAction *>("select-project");
    auto *agent = window.findChild<QAction *>("tool-mode");
    auto *send = window.findChild<QPushButton *>("send");
    QVERIFY(folder && agent && send);
    QTimer chooser;
    connect(&chooser, &QTimer::timeout, &window, [&] {
        for (auto *widget : QApplication::topLevelWidgets()) {
            auto *dialog = qobject_cast<QFileDialog *>(widget);
            if (dialog && dialog->isVisible()) { dialog->selectFile(project); QMetaObject::invokeMethod(dialog, "accept", Qt::QueuedConnection); chooser.stop(); }
        }
    });
    chooser.start(20);
    QTimer::singleShot(2000, &window, [&] {
        for (auto *widget : QApplication::topLevelWidgets()) {
            if (auto *dialog = qobject_cast<QFileDialog *>(widget); dialog && dialog->isVisible()) dialog->reject();
        }
    });
    folder->trigger();
    QVERIFY(!chooser.isActive());
    QTRY_VERIFY(window.findChild<QLabel *>("status")->text().contains("Motor simulado listo"));
    agent->trigger();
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
