#include "backend.h"
#include "conversations.h"
#include "message_content.h"
#include "file_tools.h"
#include "tool_proposal.h"
#include "model_dialog.h"
#ifdef JULIA_UI_MV2
#include "mv2_writer.h"
#include "mv2_preflight.h"
#include "mv2_search.h"
#endif

#include <QAction>
#include <QElapsedTimer>
#include <QActionGroup>
#include <QApplication>
#include <QComboBox>
#include <QBuffer>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QHBoxLayout>
#include <QInputDialog>
#include <QImageReader>
#include <QKeyEvent>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLabel>
#include <QLineEdit>
#include <QLocale>
#include <QMenuBar>
#include <QMessageBox>
#include <QProgressDialog>
#include <QProcess>
#include <QRegularExpression>
#include <QPixmap>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QSaveFile>
#include <QScrollBar>
#include <QSettings>
#include <QSignalBlocker>
#include <QStandardPaths>
#include <QSet>
#include <QStyle>
#include <QTextBrowser>
#include <QTextDocument>
#include <QUrl>
#include <QVector>
#include <algorithm>
#include <QUuid>
#include <QVBoxLayout>
#include <QWidget>
#include <memory>
#include <functional>
#include <tuple>

class MessageEditor : public QPlainTextEdit {
public:
    std::function<void()> sendMessage;
protected:
    void keyPressEvent(QKeyEvent *event) override {
        if ((event->key() == Qt::Key_Return || event->key() == Qt::Key_Enter) && event->modifiers() == Qt::NoModifier) {
            if (sendMessage) sendMessage();
            event->accept();
            return;
        }
        QPlainTextEdit::keyPressEvent(event);
    }
};

class ChatWindow : public QWidget {
public:
    ChatWindow() {
        setWindowTitle("Julia");
        resize(900, 760);
        setMinimumSize(360, 460);
        setObjectName("window");
        auto *root = new QVBoxLayout(this);
        root->setContentsMargins(22, 22, 22, 22);
        root->setSpacing(14);
        auto *menuBar = new QMenuBar;
        root->setMenuBar(menuBar);
        auto *chatMenu = menuBar->addMenu("&Conversación");
        auto *engineMenu = menuBar->addMenu("&Motor");
        auto *projectMenu = menuBar->addMenu("&Proyecto");
        auto *viewMenu = menuBar->addMenu("&Vista");
        chatMenu->setIcon(style()->standardIcon(QStyle::SP_FileDialogListView));
        engineMenu->setIcon(style()->standardIcon(QStyle::SP_ComputerIcon));
        projectMenu->setIcon(style()->standardIcon(QStyle::SP_DirOpenIcon));
        viewMenu->setIcon(style()->standardIcon(QStyle::SP_DesktopIcon));
        auto addAction = [this](QMenu *menu, const QString &label, QStyle::StandardPixmap icon) {
            return menu->addAction(style()->standardIcon(icon), label);
        };
        newConversation_ = addAction(chatMenu, "&Nueva conversación", QStyle::SP_FileIcon);
        newConversation_->setShortcut(QKeySequence::New);
        renameConversation_ = addAction(chatMenu, "&Renombrar…", QStyle::SP_FileDialogDetailedView);
        importMvp_ = addAction(chatMenu, "&Importar conversaciones…", QStyle::SP_DialogOpenButton);
        forgetMemory_ = addAction(chatMenu, "Olvidar &memoria de esta conversación", QStyle::SP_DialogResetButton);
        forgetMemory_->setObjectName("forget-memory");
        connect(forgetMemory_, &QAction::triggered, this, [this] { forgetConversationMemory(); });
        shareMemory_ = addAction(chatMenu, "Compartir &memoria entre conversaciones", QStyle::SP_DriveNetIcon);
        shareMemory_->setObjectName("share-memory");
        shareMemory_->setCheckable(true);
        connect(shareMemory_, &QAction::toggled, this, [this](bool enabled) {
            QSettings saved(previewDirectory() + "/settings.ini", QSettings::IniFormat);
            saved.setValue("memory/shared", enabled);
            status_->setText(enabled ? "Memoria compartida entre conversaciones activada."
                                     : "Memoria compartida entre conversaciones desactivada.");
        });
#ifdef JULIA_UI_MV2
        importMv2_ = addAction(chatMenu, "Retomar conversación MV2…", QStyle::SP_DialogOpenButton);
        importMv2_->setObjectName("import-mv2");
        connect(importMv2_, &QAction::triggered, this, [this] { resumeMv2(); });
        searchMv2_ = addAction(chatMenu, "&Buscar en una memoria MV2…", QStyle::SP_FileDialogContentsView);
        searchMv2_->setObjectName("search-mv2");
        connect(searchMv2_, &QAction::triggered, this, [this] { searchMv2(); });
        exportMv2_ = addAction(chatMenu, "&Exportar texto a una memoria MV2…", QStyle::SP_DialogSaveButton);
        exportMv2_->setObjectName("export-mv2");
        connect(exportMv2_, &QAction::triggered, this, [this] { exportConversationMv2(); });
#endif
        engineMenu_ = engineMenu->addMenu("Motor de &inferencia");
        engineMenu_->setObjectName("inference-engine-menu");
        engineMenu_->setIcon(style()->standardIcon(QStyle::SP_ComputerIcon));
        auto *engines = new QActionGroup(this);
        for (const auto &name : {QStringLiteral("llama.cpp"), QStringLiteral("inference-engine")}) {
            if (engineExecutable(name).isEmpty()) continue;
            auto *action = addAction(engineMenu_, name, QStyle::SP_ComputerIcon);
            engines->addAction(action);
            action->setCheckable(true);
            action->setData(name);
        }
        connect(engines, &QActionGroup::triggered, this, [this](QAction *action) {
            const auto selected = action->data().toString();
            if (selected == engineName_) return;
            if (backend_.switchEngine(engineExecutable(selected))) {
                engineName_ = selected;
                QSettings saved(previewDirectory() + "/settings.ini", QSettings::IniFormat);
                saved.setValue("engine/implementation", engineName_);
            }
            updateEngineMenu();
        });
        deviceMenu_ = engineMenu_->addMenu("&Dispositivo");
        deviceMenu_->setObjectName("inference-device-menu");
        auto *devices = new QActionGroup(this);
        for (const auto &item : {std::tuple{"CPU cuantizada", "cpu", "backend-cpu"},
                                 std::tuple{"OpenCL (GPU Intel)", "opencl_gen9", "backend-opencl"},
                                 std::tuple{"Automático", "auto", "backend-auto"}}) {
            auto *action = deviceMenu_->addAction(std::get<0>(item));
            action->setObjectName(std::get<2>(item));
            action->setCheckable(true);
            action->setData(std::get<1>(item));
            devices->addAction(action);
        }
        connect(devices, &QActionGroup::triggered, this, [this](QAction *action) {
            const auto backend = action->data().toString();
            if (engineName_ != "inference-engine" || backend == backend_.preferredBackend()) return;
            const auto previous = backend_.preferredBackend();
            if (!backend_.switchBackend(backend)) {
                backend_.setPreferredBackend(previous);
                status_->setText("No se pudo cambiar el dispositivo. Espera a que el motor esté listo y vuelve a intentarlo.");
                updateDeviceMenu();
                return;
            }
            QSettings saved(previewDirectory() + "/settings.ini", QSettings::IniFormat);
            saved.setValue("engine/backend", backend);
            saved.sync();
            updateDeviceMenu();
        });
        modelsButton_ = addAction(engineMenu, "&Modelos…", QStyle::SP_DriveHDIcon);
        auto *retry = addAction(engineMenu, "&Reintentar inicio", QStyle::SP_BrowserReload);
        cancelButton_ = addAction(engineMenu, "&Cancelar tarea", QStyle::SP_BrowserStop);
        connect(cancelButton_, &QAction::triggered, this, [this] { backend_.cancel(); });
        connect(retry, &QAction::triggered, this, [this] { backend_.start(backendPath()); });
        folderButton_ = addAction(projectMenu, "&Ver carpeta…", QStyle::SP_DirOpenIcon);
        folderButton_->setObjectName("select-project");
        readButton_ = addAction(projectMenu, "&Leer archivo…", QStyle::SP_FileDialogContentsView);
        createButton_ = addAction(projectMenu, "&Crear archivo…", QStyle::SP_DialogSaveButton);
        indexButton_ = addAction(projectMenu, "&Indexar proyecto", QStyle::SP_FileDialogListView);
        indexButton_->setObjectName("index-project");
        projectMenu->addSeparator();
        agentButton_ = addAction(projectMenu, "&Modo herramientas", QStyle::SP_ComputerIcon);
        agentButton_->setObjectName("tool-mode");
        agentButton_->setCheckable(true);
        agentButton_->setToolTip("El modelo propone herramientas y tú confirmas cada operación.");
        speechAction_ = addAction(viewMenu, "&Leer respuestas en voz alta", QStyle::SP_MediaVolume);
        speechAction_->setObjectName("speak-answers");
        speechAction_->setCheckable(true);
        speechAction_->setToolTip("Lee las nuevas respuestas en español mediante Speech Dispatcher.");
        speech_.setStandardOutputFile(QProcess::nullDevice());
        speech_.setStandardErrorFile(QProcess::nullDevice());
        connect(&speech_, &QProcess::errorOccurred, this, [this](QProcess::ProcessError error) {
            if (error == QProcess::FailedToStart) speechFailed();
        });
        connect(&speech_, qOverload<int, QProcess::ExitStatus>(&QProcess::finished),
                this, [this](int code, QProcess::ExitStatus result) {
            if (code != 0 || result == QProcess::CrashExit) speechFailed();
        });
        auto *showThinking = addAction(viewMenu, "&Desplegar razonamiento", QStyle::SP_ArrowDown);
        showThinking->setCheckable(true);
        connect(showThinking, &QAction::toggled, this, [this](bool show) {
            expandThinking_ = show;
            thinkingOverrides_.clear();
            render(true);
        });

        auto *heading = new QHBoxLayout;
        avatar_ = new QLabel;
        avatar_->setObjectName("avatar");
        avatar_->setAlignment(Qt::AlignCenter);
        avatar_->setFixedSize(72, 72);
        auto *titles = new QVBoxLayout;
        auto *title = new QLabel("Julia"); title->setObjectName("title");
        status_ = new QLabel("Preparando Julia…");
        status_->setObjectName("status");
        status_->setTextFormat(Qt::PlainText);
        status_->setWordWrap(true);
        titles->addWidget(title);
        titles->addWidget(status_);
        heading->addWidget(avatar_);
        heading->addLayout(titles, 1);
        auto *stop = new QPushButton(cancelButton_->icon(), "Detener");
        connect(stop, &QPushButton::clicked, cancelButton_, &QAction::trigger);
        connect(cancelButton_, &QAction::changed, stop, [stop, this] {
            stop->setVisible(cancelButton_->isEnabled());
        });
        heading->addWidget(stop);
        root->addLayout(heading);

        conversations_ = new QComboBox;
        conversations_->setAccessibleName("Conversaciones");
        root->addWidget(conversations_);
        history_ = new QTextBrowser;
        history_->setOpenLinks(false);
        connect(history_, &QTextBrowser::anchorClicked, this, [this](const QUrl &url) {
            if (url.scheme() != "julia-thinking") return;
            const auto id = url.path();
            if (!thinkingOverrides_.remove(id)) thinkingOverrides_.insert(id);
            render(true);
        });
        history_->setObjectName("history");
        history_->setAccessibleName("Conversación");
        root->addWidget(history_, 1);
        draftRow_ = new QWidget;
        auto *draftLayout = new QHBoxLayout(draftRow_);
        draftLayout->setContentsMargins(0, 0, 0, 0);
        draftLayout->setSpacing(10);
        draftAvatar_ = new QLabel;
        draftAvatar_->setFixedSize(34, 34);
        draftAvatar_->setScaledContents(true);
        draftLayout->addWidget(draftAvatar_, 0, Qt::AlignTop);
        draftReply_ = new QLabel;
        draftReply_->setTextFormat(Qt::PlainText);
        draftReply_->setWordWrap(true);
        draftReply_->setAccessibleName("Respuesta en curso de Julia");
        draftLayout->addWidget(draftReply_, 1);
        draftRow_->hide();
        root->addWidget(draftRow_);
        connect(&backend_, &Backend::answerDelta, this, [this](const QString &piece) {
            partialReply_ += piece;
            if (QStringLiteral("<think>").startsWith(partialReply_.trimmed())) return;
            const auto answer = MessageContent::splitModelReply(partialReply_).answer;
            if (answer.trimmed().isEmpty()) return;
            if (firstVisibleMs_ < 0 && turnTimer_.isValid()) firstVisibleMs_ = turnTimer_.elapsed();
            showDraft(answer.right(300), false);
            showAvatar("reply", "Julia está respondiendo");
        });
        auto *composer = new QHBoxLayout;
        auto *editor = new MessageEditor;
        editor->sendMessage = [this] { submit(); };
        input_ = editor;
        input_->setPlaceholderText("Escribe un mensaje…");
        input_->setToolTip("Intro para enviar; Mayús+Intro para una línea nueva.");
        input_->setAccessibleName("Mensaje");
        input_->setMaximumHeight(100);
        send_ = new QPushButton("Enviar"); send_->setObjectName("send");
        imageButton_ = new QPushButton("Imagen");
        imageButton_->setToolTip("Añadir imagen a la conversación; el modelo actual no puede analizarla");
        dictationButton_ = new QPushButton(style()->standardIcon(QStyle::SP_MediaPlay), "Dictar");
        dictationButton_->setToolTip("Captura voz localmente y añade la transcripción al borrador.");
        connect(dictationButton_, &QPushButton::clicked, this, [this] { toggleDictation(); });
        connect(&dictation_, &QProcess::stateChanged, this, [this] { updateSend(); });
        connect(&dictation_, &QProcess::errorOccurred, this, [this](QProcess::ProcessError error) {
            if (error == QProcess::FailedToStart)
                status_->setText("No se pudo iniciar el dictado: " + dictation_.errorString());
        });
        connect(&dictation_, qOverload<int, QProcess::ExitStatus>(&QProcess::finished),
                this, [this](int code, QProcess::ExitStatus result) {
            if (code != 0 || result == QProcess::CrashExit) {
                status_->setText(QString::fromUtf8(dictation_.readAllStandardError()).trimmed().right(500));
                return;
            }
            const auto body = QJsonDocument::fromJson(dictation_.readAllStandardOutput()).object();
            const auto words = body.value("text").toString().trimmed();
            if (words.isEmpty()) {
                status_->setText("No se detectó voz.");
                return;
            }
            if (!input_->toPlainText().trimmed().isEmpty()) input_->insertPlainText(" ");
            input_->insertPlainText(words);
            input_->setFocus();
            status_->setText("Dictado añadido al borrador.");
        });
        composer->addWidget(input_, 1);
        composer->addWidget(imageButton_);
        composer->addWidget(dictationButton_);
        composer->addWidget(send_);
        root->addLayout(composer);
        metrics_ = new QLabel("Tokens/s: —");
        metrics_->setObjectName("metrics");
        metrics_->setWordWrap(true);
        root->addWidget(metrics_, 0, Qt::AlignRight);
        setStyleSheet(R"(
            QWidget#window { background: #141721; }
            QLabel#avatar { background: white; border-radius: 12px; }
            QLabel#title { color: #f7f5ff; font-size: 30px; font-weight: bold; }
            QLabel#status, QLabel#metrics { color: #acb6ce; font-size: 13px; }
            QMenuBar, QMenu { background: #202536; color: #eef0ff; }
            QMenuBar::item { padding: 8px 12px; }
            QMenu::item { padding: 8px 26px; }
            QMenuBar::item:selected, QMenu::item:selected { background: #38385a; }
            QMenu::item:disabled { color: #82889b; }
            QComboBox { background: #202536; color: #eef0ff; border: 1px solid #3c4359;
                        border-radius: 8px; padding: 8px 12px; }
            QComboBox QAbstractItemView { background: #202536; color: #eef0ff; }
            QTextBrowser#history { background: #1b2030; color: #eef0ff; border: 1px solid #394057;
                                   border-radius: 14px; padding: 14px; font-size: 15px; }
            QPlainTextEdit { background: #242a3d; color: #f4f4ff; border: 1px solid #434c66;
                             border-radius: 10px; padding: 10px; }
            QPlainTextEdit:focus { border-color: #b7a4ff; }
            QPushButton { background: #333a51; color: #f5f5ff; border: 0;
                          border-radius: 9px; padding: 10px 14px; }
            QPushButton:hover { background: #434d69; }
            QPushButton#send { background: #c6b7ff; color: #18132a; font-weight: bold; }
            QPushButton#send:hover { background: #ddd4ff; }
            QPushButton:disabled { background: #2a2f42; color: #898fa5; }
        )");
        connect(send_, &QPushButton::clicked, this, [this] { submit(); });
        connect(modelsButton_, &QAction::triggered, this, [this] {
            auto base = qEnvironmentVariable("JULIA_HOME");
            if (base.isEmpty()) base = QDir::homePath() + "/.local/share/julia";
            auto directory = qEnvironmentVariable("JULIA_MODEL_DIR");
            if (directory.isEmpty()) directory = QDir(base).filePath("models");
            ModelDialog dialog(modelDownloaderPath(), directory, backend_.canChooseModel(),
                               backend_.preferredBackend(), this);
            if (engineName_ != "inference-engine") dialog.useCpuOnly();
            connect(&dialog, &ModelDialog::modelSelected, this, [this, &dialog](const QString &path) {
                const auto backend = dialog.selectedBackend();
                if (engineName_ == "inference-engine") backend_.setPreferredBackend(backend);
                QSettings saved(previewDirectory() + "/settings.ini", QSettings::IniFormat);
                if (engineName_ == "inference-engine") saved.setValue("engine/backend", backend);
                saved.setValue("engine/model", path);
                saved.sync();
                updateDeviceMenu();
                if (!backend_.switchModel(path)) status_->setText("No se pudo cambiar de modelo. Espera a que termine el arranque y vuelve a intentarlo.");
            });
            showAvatar("models", "Julia señala los modelos disponibles");
            dialog.exec();
            if (!backend_.busy()) hideDraft();
            updateAvatar();
        });
        connect(imageButton_, &QPushButton::clicked, this, [this] { attachImage(); });
        connect(indexButton_, &QAction::triggered, this, [this] {
            if (!backend_.supportsIndexing() || !ensureProject()) return;
            if (!append("user", "Indexar proyecto: " + projectRoot_)) return;
            if (!backend_.indexProject(projectRoot_)) append("error", "No se pudo iniciar la indexación.");
        });
        connect(folderButton_, &QAction::triggered, this, [this] {
            if (!store_ || backend_.busy()) return;
            const auto directory = QFileDialog::getExistingDirectory(this, "Selecciona una carpeta");
            if (directory.isEmpty()) return;
            projectRoot_ = directory;
            const auto result = FileTools::listDirectory(directory);
            if (!append("user", "Mostrar contenido de la carpeta: " + directory)) return;
            append(result.ok ? "tool" : "error", result.text);
        });
        connect(readButton_, &QAction::triggered, this, [this] {
            if (!ensureProject()) return;
            const auto path = QFileDialog::getOpenFileName(this, "Leer archivo del proyecto", projectRoot_);
            if (path.isEmpty()) return;
            const auto relative = QDir(projectRoot_).relativeFilePath(path);
            const auto result = FileTools::readFile(projectRoot_, relative);
            if (!append("user", "Leer archivo: " + relative)) return;
            append(result.ok ? "tool" : "error", result.text);
        });
        connect(createButton_, &QAction::triggered, this, [this] {
            if (!ensureProject()) return;
            bool accepted = false;
            const auto path = QInputDialog::getText(this, "Crear archivo", "Ruta relativa al proyecto:", QLineEdit::Normal, {}, &accepted);
            if (!accepted || path.isEmpty()) return;
            const auto content = QInputDialog::getMultiLineText(this, "Crear archivo", "Contenido:", {}, &accepted);
            if (!accepted) return;
            QMessageBox confirm(QMessageBox::Question, "Confirmar creación", "Crear el archivo «" + path + "» en:\n" + projectRoot_ + "\n\nNo se sobrescribirá ningún archivo existente.", QMessageBox::Yes | QMessageBox::No, this);
            confirm.setDetailedText(content);
            confirm.setDefaultButton(QMessageBox::No);
            if (confirm.exec() != QMessageBox::Yes) return;
            if (!append("user", "Crear archivo: " + path)) return;
            const auto result = FileTools::createFile(projectRoot_, path, content);
            append(result.ok ? "tool" : "error", result.text);
        });
        connect(newConversation_, &QAction::triggered, this, [this] {
            QString error;
            if (!store_ || !store_->create("Nueva conversación", &error)) {
                QMessageBox::warning(this, "Conversaciones", "No se pudo crear la conversación: " + error);
                return;
            }
            refreshConversations(); render();
            primePending_ = true;
            primeActiveConversation();
        });
        connect(renameConversation_, &QAction::triggered, this, [this] {
            if (!store_) return;
            bool accepted = false;
            const auto title = QInputDialog::getText(this, "Renombrar conversación", "Título:", QLineEdit::Normal,
                                                      store_->active().value("title").toString(), &accepted);
            if (!accepted) return;
            QString error;
            if (!store_->setTitle(title, &error)) QMessageBox::warning(this, "Conversaciones", error);
            refreshConversations();
        });
        connect(importMvp_, &QAction::triggered, this, [this] {
            if (!store_ || backend_.busy()) return;
            const auto source = mvpConversationsDirectory();
            if (!QFileInfo::exists(source)) {
                QMessageBox::information(this, "Importar del MVP", "No se encontró la carpeta de conversaciones del MVP:\n" + source);
                return;
            }
            const auto answer = QMessageBox::question(
                this, "Importar del MVP",
                "Se leerán las conversaciones de:\n" + source +
                    "\n\nNo se modificarán los originales ni se sobrescribirán conversaciones existentes. ¿Continuar?",
                QMessageBox::Yes | QMessageBox::No, QMessageBox::No);
            if (answer != QMessageBox::Yes) return;
            Conversations::ImportSummary summary;
            QString error;
            if (!store_->importMvp(source, &summary, &error)) {
                QMessageBox::warning(this, "Importar del MVP", "No se pudo completar la importación: " + error);
                return;
            }
            refreshConversations();
            render();
            status_->setText(QString("Importación del MVP: %1 nuevas, %2 ya existentes, %3 no válidas.")
                                 .arg(summary.imported).arg(summary.skipped).arg(summary.invalid));
        });
        connect(conversations_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this](int index) {
            if (store_ && index >= 0 && store_->select(conversations_->itemData(index).toString())) {
                render();
                primePending_ = true;
                primeActiveConversation();
            }
        });
        connect(&backend_, &Backend::statusChanged, status_, &QLabel::setText);
        connect(&backend_, &Backend::stateChanged, this, [this] { updateSend(); });
        connect(&backend_, &Backend::memoryRecalled, this, [this] {
            metrics_->setText("Memoria de esta conversación · 0 tokens generados");
        });
        connect(&backend_, &Backend::memoryUpdated, this, [this](const QJsonObject &memory) {
            if (!store_) return;
            QString error;
            if (!store_->setMemory(memory, &error))
                status_->setText("No se pudo guardar la memoria: " + error);
        });
#ifdef JULIA_UI_MV2
        connect(&backend_, &Backend::rankingReceived, this, [this](const QJsonArray &scores) {
            if (pendingMv2Conversations_.isEmpty()) return;
            const auto conversations = pendingMv2Conversations_;
            pendingMv2Conversations_.clear();
            QVector<Mv2Match> matches;
            for (int index = 0; index < conversations.size() && index < scores.size(); ++index) {
                const double score = scores.at(index).toDouble();
                matches.append({index, score, conversations.at(index).text.left(160).simplified()});
            }
            std::sort(matches.begin(), matches.end(), [](const Mv2Match &left, const Mv2Match &right) {
                return left.score > right.score;
            });
            if (matches.size() > 8) matches.resize(8);
            showMv2Matches(conversations, matches);
        });
#endif
        connect(&backend_, &Backend::generationMeasured, this, [this](
            qint64 tokens, double rate, qint64 cached, qint64 prompt, double prefill, const QString &reason) {
            auto detail = QString("Entrada %1 s · %2 de %3 en caché · generación %4 tokens/s · %5 tokens")
                .arg(QLocale().toString(prefill, 'f', 2), QLocale().toString(cached),
                     QLocale().toString(prompt), QLocale().toString(rate, 'f', 1),
                     QLocale().toString(tokens));
            if (reason == "length") detail += " · límite de tokens alcanzado";
            metrics_->setText(detail);
        });
        connect(&backend_, &Backend::generationCancelled, this, [this] {
            hideDraft();
            if (turnTimer_.isValid()) turnTimer_.invalidate();
            metrics_->setText("Generación detenida.");
            status_->setText("Generación detenida.");
        });
        connect(&backend_, &Backend::answerReceived, this, [this](const QString &text) {
            if (turnTimer_.isValid()) {
                const auto elapsed = turnTimer_.elapsed();
                const bool visible = !MessageContent::splitModelReply(text).answer.trimmed().isEmpty();
                const auto first = firstVisibleMs_ >= 0 ? firstVisibleMs_ : elapsed;
                const auto firstLabel = visible
                    ? QString("primera respuesta %1 s").arg(QLocale().toString(first / 1000.0, 'f', 2))
                    : QString("sin respuesta visible");
                metrics_->setText(QString("Total %1 s · %2 · %3")
                    .arg(QLocale().toString(elapsed / 1000.0, 'f', 2), firstLabel, metrics_->text()));
                turnTimer_.invalidate();
            }
            appendAnswer(text);
        });
        connect(&backend_, &Backend::stateChanged, this, [this] {
            primeActiveConversation();
        });
        connect(&backend_, &Backend::requestFailed, this, [this](const QString &text) {
#ifdef JULIA_UI_MV2
            pendingMv2Conversations_.clear();
#endif
            primePending_ = false;
            append("error", text);
            finishAgent();
        });
        connect(&backend_, &Backend::planReceived, this, [this](const QString &text) { handlePlan(text); });
        connect(&backend_, &Backend::indexCompleted, this, [this](const QString &text) { append("tool", text); });
        QSettings saved(previewDirectory() + "/settings.ini", QSettings::IniFormat);
        const auto requestedEngine = qEnvironmentVariable("JULIA_ENGINE",
            saved.value("engine/implementation", "inference-engine").toString());
        if (!engineExecutable(requestedEngine).isEmpty()) engineName_ = requestedEngine;
        load();
        updateSend();
        {
            const QSignalBlocker blocker(shareMemory_);
            shareMemory_->setChecked(saved.value("memory/shared", false).toBool());
        }
        const auto environmentBackend = qEnvironmentVariable("JULIA_INFERENCE_BACKEND", qEnvironmentVariable("JULIA_IH_BACKEND")).trimmed();
        backend_.setPreferredBackend(environmentBackend.isEmpty()
                                         ? saved.value("engine/backend", "cpu").toString()
                                         : environmentBackend);
        updateDeviceMenu();
        const auto environmentModel = qEnvironmentVariable("JULIA_CPP_MODEL");
        const auto savedModel = saved.value("engine/model").toString();
        if (environmentModel.isEmpty() && !savedModel.isEmpty() && QFileInfo::exists(savedModel))
            backend_.setInitialModel(savedModel);
        else if (environmentModel.isEmpty())
            prepareFirstModel(saved, environmentModel, savedModel);
        backend_.setIndexDirectory(previewDirectory() + "/index");
        backend_.start(backendPath());
    }

    ~ChatWindow() override {
        // Stop late engine output before store_ and the widgets are destroyed.
        disconnect(&backend_, nullptr, this, nullptr);
        disconnect(&speech_, nullptr, this, nullptr);
        disconnect(&dictation_, nullptr, this, nullptr);
        if (dictation_.state() == QProcess::NotRunning) return;
        dictation_.disconnect(this);
        dictation_.closeWriteChannel();
        if (!dictation_.waitForFinished(2500)) {
            dictation_.kill();
            dictation_.waitForFinished(500);
        }
    }

private:
    bool ensureProject() {
        if (!store_ || backend_.busy()) return false;
        if (!projectRoot_.isEmpty()) return true;
        projectRoot_ = QFileDialog::getExistingDirectory(this, "Selecciona una carpeta de proyecto");
        return !projectRoot_.isEmpty();
    }
    static QString engineExecutable(const QString &name) {
        QString executable;
        if (name == "inference-engine") executable = "julia-inference-engine";
        else if (name == "llama.cpp") executable = "julia-engine-cpp";
        else return {};
        const auto base = QCoreApplication::applicationDirPath();
        for (const auto &candidate : {base + "/engine/" + executable, base + "/" + executable})
            if (QFileInfo(candidate).isExecutable()) return candidate;
        return QStandardPaths::findExecutable(executable);
    }
    QString backendPath() const {
        const auto configured = qEnvironmentVariable("JULIA_BACKEND");
        if (!configured.isEmpty()) return configured;
        const auto executable = engineExecutable(engineName_);
        if (!executable.isEmpty()) return executable;
        return engineName_ == "llama.cpp" ? QStringLiteral("julia-engine-cpp")
                                          : QStringLiteral("julia-inference-engine");
    }
    void updateEngineMenu() {
        for (auto *action : engineMenu_->actions())
            action->setChecked(action->data().toString() == engineName_);
        engineMenu_->setEnabled(!engineMenu_->actions().isEmpty() &&
                                qEnvironmentVariableIsEmpty("JULIA_BACKEND") &&
                                !agentActive_ && backend_.canChooseModel());
        updateDeviceMenu();
    }
    void updateDeviceMenu() {
        if (!deviceMenu_) return;
        for (auto *action : deviceMenu_->actions())
            action->setChecked(action->data().toString() == backend_.preferredBackend());
        deviceMenu_->setEnabled(engineName_ == "inference-engine" &&
                                qEnvironmentVariableIsEmpty("JULIA_BACKEND") &&
                                !agentActive_ && backend_.canChooseModel());
    }
    static QString modelDownloaderPath() {
        const auto configured = qEnvironmentVariable("JULIA_MODEL_DOWNLOADER");
        if (!configured.isEmpty()) return configured;
        const auto base = QCoreApplication::applicationDirPath();
        for (const auto &candidate : {base + "/engine/julia-model-download", base + "/julia-model-download"})
            if (QFileInfo(candidate).isExecutable()) return candidate;
        return QStringLiteral("julia-model-download");
    }
    static QString defaultModelDirectory() {
        auto base = qEnvironmentVariable("JULIA_HOME");
        if (base.isEmpty()) base = QDir::homePath() + "/.local/share/julia";
        auto directory = qEnvironmentVariable("JULIA_MODEL_DIR");
        if (directory.isEmpty()) directory = QDir(base).filePath("models");
        return directory;
    }

    // First run: if no model was chosen, fetch the recommended compact model
    // once so the application is usable right after installing the package.
    bool prepareFirstModel(QSettings &saved, const QString &environmentModel,
                           const QString &savedModel) {
        if (!environmentModel.isEmpty()) return false;
        if (!savedModel.isEmpty() && QFileInfo::exists(savedModel)) return false;
        if (qEnvironmentVariable("JULIA_AUTO_MODEL") == "0") return false;
        const auto directory = defaultModelDirectory();
        const auto path = QDir(directory).filePath("lfm2.5-230m.gguf");
        if (!QFileInfo::exists(path)) {
            if (!QDir().mkpath(directory)) return false;
            QProgressDialog progress("Descargando el modelo recomendado…",
                                     "Cancelar", 0, 100, this);
            progress.setWindowTitle("Primera ejecución");
            progress.setWindowModality(Qt::ApplicationModal);
            progress.setMinimumDuration(0);
            progress.setAutoClose(false);
            progress.setAutoReset(false);
            QProcess download;
            QByteArray errors;
            connect(&download, &QProcess::readyReadStandardError, this,
                    [&] {
                        errors.append(download.readAllStandardError());
                        if (errors.size() > 8192) errors = errors.right(8192);
                        const auto matches = QRegularExpression("(\\d{1,3})%")
                                                 .globalMatch(QString::fromUtf8(errors));
                        auto it = matches;
                        int percent = -1;
                        while (it.hasNext()) percent = it.next().captured(1).toInt();
                        if (percent >= 0) progress.setValue(qBound(0, percent, 100));
                    });
            connect(&progress, &QProgressDialog::canceled, this,
                    [&] { download.terminate(); });
            connect(&download, qOverload<int, QProcess::ExitStatus>(&QProcess::finished),
                    &progress, [&] {
                        progress.setValue(100);
                        progress.accept();
                    });
            download.start(modelDownloaderPath(),
                           {"--id", "lfm2.5-230m", "--directory", directory});
            if (!download.waitForStarted(10000)) {
                progress.close();
                return false;
            }
            progress.exec();
            if (progress.wasCanceled()) {
                download.kill();
                download.waitForFinished(3000);
                return false;
            }
            download.waitForFinished(-1);
            if (download.exitStatus() != QProcess::NormalExit ||
                download.exitCode() != 0 || !QFileInfo::exists(path)) {
                progress.close();
                QMessageBox::warning(
                    this, "Modelo recomendado",
                    QString("No se pudo descargar el modelo recomendado. Abre "
                            "«Modelos» para elegir otro o revisar la conexión.\n\n") +
                        QString::fromUtf8(errors).right(800));
                return false;
            }
            progress.setValue(100);
        }
        saved.setValue("engine/model", path);
        saved.sync();
        backend_.setInitialModel(path);
        return true;
    }

    static QString previewDirectory() {
        auto dir = qEnvironmentVariable("JULIA_QT_HOME");
        if (!dir.isEmpty()) {
            QDir().mkpath(dir);
            QFile::setPermissions(dir, QFileDevice::ReadOwner |
                                          QFileDevice::WriteOwner |
                                          QFileDevice::ExeOwner);
            return dir;
        }
        static QString cached;
        if (cached.isEmpty()) {
            const auto base = QDir::homePath() + "/.local/share/julia/qt";
            const auto old = QDir::homePath() + "/.local/share/julia-qt-preview";
            if (!QDir(base).exists() && QDir(old).exists()) QDir().rename(old, base);
            cached = base;
        }
        QDir().mkpath(cached);
        QFile::setPermissions(cached, QFileDevice::ReadOwner |
                                          QFileDevice::WriteOwner |
                                          QFileDevice::ExeOwner);
        return cached;
    }
    static QString mvpConversationsDirectory() {
        auto base = qEnvironmentVariable("JULIA_HOME");
        if (base.isEmpty()) base = QDir::homePath() + "/.local/share/julia";
        return QDir(base).filePath("conversations");
    }
    void load() {
        store_ = std::make_unique<Conversations>(previewDirectory() + "/conversations");
        QString error;
        if (!store_->load(&error)) {
            QMessageBox::warning(this, "Conversaciones", error);
            store_.reset();
            return;
        }
        if (store_->list().isEmpty()) {
            QFile old(previewDirectory() + "/history.json");
            if (old.exists()) {
                if (!old.open(QIODevice::ReadOnly)) {
                    QMessageBox::warning(this, "Historial anterior", "No se puede leer el historial anterior: " + old.errorString());
                    store_.reset(); return;
                }
                const auto doc = QJsonDocument::fromJson(old.readAll());
                if (!doc.isArray() || !store_->importPreview(doc.array(), &error)) {
                    QMessageBox::warning(this, "Historial anterior", "No se pudo importar el historial; se ha conservado el archivo original. " + error);
                    store_.reset(); return;
                }
            } else if (!store_->create("Nueva conversación", &error)) {
                QMessageBox::warning(this, "Conversaciones", error);
                store_.reset(); return;
            }
        }
        refreshConversations();
        render();
        primePending_ = true;
        primeActiveConversation();
    }
#ifdef JULIA_UI_MV2
    bool importMv2Conversation(const Mv2Conversation &conversation) {
        QString error;
        if (!store_->importPreview(conversation.history, &error, conversation.title)) {
            QMessageBox::warning(this, "Memoria MV2", error);
            return false;
        }
        if (!store_->setMemoryState(conversation.memory, conversation.forgotten, &error)) {
            QMessageBox::warning(this, "Memoria MV2", error);
            return false;
        }
        refreshConversations();
        render();
        primePending_ = true;
        primeActiveConversation();
        return true;
    }

    void resumeMv2() {
        const auto path = QFileDialog::getExistingDirectory(this, "Abrir memoria MV2");
        if (path.isEmpty()) return;
        const auto report = inspectMv2Memory(path, true);
        const auto conversations = extractMv2Conversations(report);
        if (conversations.isEmpty()) {
            QMessageBox::warning(this, "Memoria MV2", "No se pudo recuperar una conversación confirmada de esta memoria.");
            return;
        }
        QStringList labels;
        for (int index = 0; index < conversations.size(); ++index)
            labels << QString("%1 · %2").arg(index + 1).arg(conversations[index].firstMessage.left(64));
        const auto choice = QInputDialog::getItem(this, "Retomar memoria", "Conversación", labels, 0, false);
        if (choice.isEmpty()) return;
        importMv2Conversation(conversations.at(labels.indexOf(choice)));
    }

    void showMv2Matches(const QVector<Mv2Conversation> &conversations,
                        const QVector<Mv2Match> &matches) {
        if (matches.isEmpty()) {
            QMessageBox::information(this, "Buscar en MV2",
                                     "No hay conversaciones que coincidan con la búsqueda.");
            return;
        }
        QStringList labels;
        for (const auto &match : matches) {
            const auto &conversation = conversations.at(match.index);
            labels << QString("%1 · %2 — %3").arg(match.index + 1)
                          .arg(conversation.title.left(48), match.snippet.left(120));
        }
        const auto choice = QInputDialog::getItem(this, "Resultados de la búsqueda",
                                                  "Conversación", labels, 0, false);
        if (choice.isEmpty()) return;
        importMv2Conversation(conversations.at(matches.at(labels.indexOf(choice)).index));
    }

    void searchMv2() {
        const auto path = QFileDialog::getExistingDirectory(this, "Abrir memoria MV2");
        if (path.isEmpty()) return;
        const auto report = inspectMv2Memory(path, true);
        const auto conversations = extractMv2Conversations(report);
        if (conversations.isEmpty()) {
            QMessageBox::warning(this, "Buscar en MV2", "No se pudo recuperar una conversación confirmada de esta memoria.");
            return;
        }
        bool accepted = false;
        const auto query = QInputDialog::getText(this, "Buscar en memoria MV2",
                                                 "Palabras clave o pregunta:", QLineEdit::Normal,
                                                 QString(), &accepted);
        if (!accepted) return;
        if (backend_.ready() && !backend_.busy()) {
            QJsonArray documents;
            QJsonArray ids;
            for (const auto &conversation : conversations) {
                documents.append(conversation.text.left(4000));
                ids.append(conversation.id);
            }
            pendingMv2Conversations_ = conversations;
            if (backend_.rank(query, documents, ids, path, true)) {
                status_->setText("Calculando relevancia semántica local…");
                return;
            }
            pendingMv2Conversations_.clear();
        }
        showMv2Matches(conversations, searchMv2Conversations(conversations, query, 8));
    }
    void exportConversationMv2() {
        if (!store_ || backend_.busy() || agentActive_) return;
        const auto active = store_->active();
        const auto now = QDateTime::currentDateTimeUtc();
        const auto timestamp = now.toString(Qt::ISODateWithMs);
        QJsonArray messages;
        for (const auto &value : active.value("messages").toArray()) {
            const auto entry = value.toObject();
            const auto role = entry.value("role").toString();
            const auto content = entry.value("text").toString();
            if ((role != "user" && role != "assistant") || content.trimmed().isEmpty()) continue;
            const auto date = QDateTime::fromString(entry.value("timestamp").toString(), Qt::ISODate);
            messages.append(QJsonObject{{"role", role == "user" ? "User" : "Assistant"},
                {"content", content}, {"timestamp", date.isValid() ? date.toUTC().toString(Qt::ISODateWithMs) : timestamp},
                {"tokens", QJsonValue::Null}});
        }
        if (messages.isEmpty()) {
            status_->setText("La conversación no tiene texto para exportar.");
            return;
        }
        const auto path = QFileDialog::getSaveFileName(this, "Crear directorio para la memoria MV2",
                                                       QDir::home().filePath("julia-memory"));
        if (path.isEmpty()) return;
        const auto frame = [time = now.toSecsSinceEpoch()](const QJsonObject &payload, const QJsonArray &tags) {
            const auto bytes = QJsonDocument(payload).toJson(QJsonDocument::Compact);
            return QJsonObject{{"timestamp", time}, {"etiquetas", tags},
                               {"contenido_base64", QString::fromLatin1(bytes.toBase64())}};
        };
        const auto core = frame({{"agent", "Julia"}, {"version", "1.0.0"}, {"created_at", timestamp}},
                                {"type=core", "section=identity"});
        QJsonObject conversation{{"id", active.value("id")}, {"timestamp", timestamp},
                                 {"messages", messages}, {"model_used", QString()}, {"tokens_used", 0}};
        if (!active.value("memory").toObject().isEmpty())
            conversation.insert("memory", active.value("memory"));
        if (!active.value("memory_forget").toObject().isEmpty())
            conversation.insert("memory_forget", active.value("memory_forget"));
        const auto conversationFrame = frame(conversation, {"type=conversation"});
        const QJsonArray segments{QJsonObject{{"segmento", "core"}, {"frames", QJsonArray{core}}},
            QJsonObject{{"segmento", "conversation_segments/chat.mv2"}, {"frames", QJsonArray{conversationFrame}}}};
        const auto error = recreateMv2Memory(path, {{"ok", true}, {"segmentos", segments}});
        if (!error.isEmpty()) {
            QMessageBox::warning(this, "Exportar memoria MV2", error);
            return;
        }
        status_->setText("Memoria MV2 exportada a " + path);
    }
#endif
    void appendAnswer(const QString &text) {
        const auto reply = MessageContent::splitModelReply(text);
        auto blocks = MessageContent::fromText(reply.answer);
        if (!reply.thinking.isEmpty())
            blocks.prepend(QJsonObject{{"type", "thinking"}, {"text", reply.thinking}});
        if (appendBlocks("assistant", reply.answer, blocks) && speechAction_->isChecked() &&
            !reply.answer.trimmed().isEmpty() && speech_.state() == QProcess::NotRunning) {
            speech_.start("spd-say", {"-l", "es", "--", reply.answer.left(4000)});
        }
    }
    void speechFailed() {
        speechAction_->setChecked(false);
        status_->setText("La lectura en voz alta requiere Speech Dispatcher operativo.");
    }
    bool append(const QString &role, const QString &text) {
        return appendBlocks(role, text, MessageContent::fromText(text));
    }
    bool appendBlocks(const QString &role, const QString &text, const QJsonArray &blocks) {
        QString error;
        if (!store_ || !store_->appendBlocks(role, text, blocks, &error)) {
            QMessageBox::warning(this, "Error al guardar", "No se pudo guardar la conversación: " + error);
            return false;
        }
        refreshConversations();
        render();
        return true;
    }
    void refreshConversations() {
        if (!store_) return;
        const QSignalBlocker blocker(conversations_);
        const auto activeId = store_->active().value("id").toString();
        conversations_->clear();
        for (const auto &item : store_->list()) {
            conversations_->addItem(item.value("title").toString(), item.value("id").toString());
        }
        conversations_->setCurrentIndex(conversations_->findData(activeId));
    }
    void render(bool preserveScroll = false) {
        auto *scroll = history_->verticalScrollBar();
        const int position = scroll->value();
        QString html = "<html><body><div style='color:#eef0ff'>";
        const auto messages = store_ ? store_->active().value("messages").toArray() : QJsonArray();
        if (messages.isEmpty()) {
            html += QStringLiteral(
                "<div style='text-align:center;margin-top:24px'>"
                "<img src=':/julia/welcome' width='300' alt='Julia sonriendo frente al ordenador'>"
                "<p style='color:#b4bdd5;margin-top:18px'>Hola, soy Julia. ¿En qué puedo ayudarte?</p>"
                "<p style='color:#8792ad;font-size:12px'>Intro para enviar · Mayús+Intro para una línea nueva</p>"
                "</div>");
        }
        for (const auto &value : messages) {
            const auto item = value.toObject();
            const auto role = item.value("role").toString();
            const auto name = role == "user" ? "Tú" : role == "error" ? "Aviso" : role == "tool" ? "Herramienta" : "Julia";
            const auto color = role == "user" ? "#ffab80" : role == "error" ? "#ff8b8b" : "#d8c8ff";
            const auto blocks = item.value("blocks").isArray() ? item.value("blocks").toArray() : MessageContent::fromText(item.value("text").toString());
            const auto stamp = QDateTime::fromString(item.value("timestamp").toString(), Qt::ISODate);
            const auto time = stamp.isValid() ? stamp.toLocalTime().toString("HH:mm") : QString();
            const auto label = QString("<b style='color:%1'>%2</b>%3").arg(color, name,
                time.isEmpty() ? QString() : QString("<span style='color:#8792ad;font-size:11px'> · %1</span>").arg(time));
            QJsonArray visible;
            for (const auto &value : blocks) {
                const auto block = value.toObject();
                const auto type = block.value("type").toString();
                if (type == "thinking") {
                    const auto id = item.value("id").toString();
                    const bool open = expandThinking_ != thinkingOverrides_.contains(id);
                    html += QString("<p><a style='color:#c6b7ff' href='julia-thinking:%1'>%2 razonamiento</a></p>")
                                .arg(id.toHtmlEscaped(), open ? "▾ Ocultar" : "▸ Mostrar");
                    if (open) html += "<p style='color:#b4bdd5'>" +
                        block.value("text").toString().toHtmlEscaped().replace('\n', "<br>") + "</p>";
                    continue;
                }
                visible.append(value);
                if (type != "image") continue;
                const auto encoded = block.value("data").toString().toLatin1();
                if (encoded.size() > 7 * 1024 * 1024) continue;
                const auto image = decodeImage(QByteArray::fromBase64(encoded));
                if (!image.isNull()) history_->document()->addResource(QTextDocument::ImageResource,
                    QUrl("julia-image:" + block.value("id").toString()), image);
            }
            const auto body = MessageContent::asHtml(visible);
            if (role == "assistant") {
                html += QString("<table cellspacing='0' cellpadding='0' style='margin-top:16px'><tr>"
                                "<td valign='top'><img src=':/julia/avatar' width='40' height='40' alt='Julia'></td>"
                                "<td style='padding-left:10px'>%1%2</td></tr></table>").arg(label, body);
            } else {
                html += QString("<p style='margin-top:16px'>%1</p>%2").arg(label, body);
            }
        }
        history_->setHtml(html + "</div></body></html>");
        scroll->setValue(preserveScroll ? position : scroll->maximum());
    }
    static QImage decodeImage(const QByteArray &bytes) {
        if (bytes.size() > 5 * 1024 * 1024) return {};
        QBuffer buffer;
        buffer.setData(bytes);
        if (!buffer.open(QIODevice::ReadOnly)) return {};
        QImageReader reader(&buffer);
        const auto format = reader.format().toLower();
        if (format != "png" && format != "jpeg") return {};
        const auto size = reader.size();
        if (!size.isValid() || qint64(size.width()) * size.height() > 16000000) return {};
        reader.setAutoTransform(true);
        return reader.read();
    }
    void attachImage() {
        if (!store_ || backend_.busy()) return;
        const auto path = QFileDialog::getOpenFileName(this, "Añadir imagen", {}, "Imágenes PNG o JPEG (*.png *.jpg *.jpeg)");
        if (path.isEmpty()) return;
        QFile file(path);
        if (!file.open(QIODevice::ReadOnly) || file.size() > 5 * 1024 * 1024) {
            QMessageBox::warning(this, "Imagen", "No se pudo abrir la imagen o supera 5 MiB."); return;
        }
        const auto bytes = file.read(5 * 1024 * 1024 + 1);
        if (decodeImage(bytes).isNull()) {
            QMessageBox::warning(this, "Imagen", "La imagen no es válida o supera 16 megapíxeles."); return;
        }
        const auto id = QUuid::createUuid().toString(QUuid::WithoutBraces);
        const QString label = "[Imagen añadida para visualización. El modelo actual no recibe su contenido.]";
        const QJsonArray blocks{QJsonObject{{"type", "text"}, {"text", label}},
                                QJsonObject{{"type", "image"}, {"id", id}, {"data", QString::fromLatin1(bytes.toBase64())}}};
        appendBlocks("user", label, blocks);
    }
    void submit() {
        const auto text = input_->toPlainText().trimmed();
        submitText(text, true);
    }
    void forgetConversationMemory() {
        if (!store_ || backend_.busy() || agentActive_) return;
        const auto fields = store_->memory().keys();
        if (fields.isEmpty()) {
            status_->setText("Esta conversación no tiene datos recordados.");
            return;
        }
        const auto choice = QMessageBox::question(
            this, "Olvidar memoria",
            "Julia dejará de usar los datos recordados de esta conversación.\n"
            "Los mensajes seguirán visibles, pero no se recuperarán como memoria.",
            QMessageBox::Yes | QMessageBox::No, QMessageBox::No);
        if (choice != QMessageBox::Yes) return;
        QString error;
        if (!store_->forgetMemory(fields, &error)) {
            QMessageBox::warning(this, "Olvidar memoria", error);
            return;
        }
        status_->setText("Julia ha olvidado la memoria de esta conversación.");
        updateSend();
    }

    void primeActiveConversation() {
        if (!primePending_ || !store_ || !backend_.ready() || backend_.busy())
            return;
        const auto active = store_->active();
        const auto id = active.value("id").toString();
        if (id.isEmpty() || primedConversations_.contains(id)) {
            primePending_ = false;
            return;
        }
        const auto history = active.value("messages").toArray();
        const auto memory = active.value("memory").toObject();
        const auto forgotten = active.value("memory_forget").toObject();
        const auto shared = shareMemory_ && shareMemory_->isChecked()
                                ? store_->fusedMemory()
                                : QJsonObject{};
        if (history.isEmpty() && memory.isEmpty() && shared.isEmpty()) {
            // Nothing stable to prefill; avoid an extra round-trip on a new
            // conversation and on engines that do not implement prime.
            primePending_ = false;
            return;
        }
        if (backend_.prime(history, memory, forgotten, id, shared))
            primedConversations_.insert(id);
        primePending_ = false;
    }

    void submitText(const QString &text, bool clearInput) {
        if (text.isEmpty() || !store_ || backend_.busy() || dictation_.state() != QProcess::NotRunning) return;
        primePending_ = false;
        if (agentButton_->isChecked()) {
            if (!backend_.ready()) { status_->setText("Espera a que el motor esté listo para usar herramientas."); return; }
            if (!ensureProject()) return;
            if (!append("user", text)) return;
            if (clearInput) input_->clear();
            agentTask_ = text; agentSteps_ = {}; agentSignatures_.clear(); agentActive_ = true;
            agentFast_ = false;
            requestPlan();
            return;
        }
        if (!backend_.canSend()) {
            status_->setText("El motor no está disponible. Pulsa Reintentar para enviar este mensaje.");
            return;
        }
        const auto active = store_->active();
        const auto history = active.value("messages").toArray();
        const auto memory = active.value("memory").toObject();
        const auto forgotten = active.value("memory_forget").toObject();
        const auto shared = shareMemory_ && shareMemory_->isChecked()
                                ? store_->fusedMemory()
                                : QJsonObject{};
        if (!append("user", text)) return;
        if (clearInput) input_->clear();
        metrics_->setText("Respuesta");
        firstVisibleMs_ = -1;
        turnTimer_.start();
        if (!backend_.sendChat(text, history, memory, forgotten,
                               active.value("id").toString(), shared)) {
            turnTimer_.invalidate();
            return;
        }
        showDraft("Julia está pensando…", true);
    }
    void finishAgent() {
        agentActive_ = false;
        agentFast_ = false;
        agentSteps_ = {};
        agentSignatures_.clear();
        if (backend_.ready()) status_->setText(backend_.readyStatus());
        updateSend();
    }
    void requestPlan() {
        if (!agentActive_) return;
        if (agentSteps_.size() >= 4) {
            append("error", "Se alcanzó el límite de cuatro operaciones. Revisa los resultados antes de continuar.");
            finishAgent(); return;
        }
        if (agentSteps_.isEmpty()) {
            const auto fast = ToolProposal::fastRoute(agentTask_);
            if (fast.valid && !fast.final) {
                agentFast_ = true;
                handlePlan(QString::fromUtf8(QJsonDocument(
                    QJsonObject{{"tool", fast.name}, {"args", fast.args}}).toJson(QJsonDocument::Compact)));
                return;
            }
        }
        const QJsonObject request{{"peticion", agentTask_}, {"resultados_no_confiables", agentSteps_}};
        const auto text = QString::fromUtf8(QJsonDocument(request).toJson(QJsonDocument::Compact));
        if (!backend_.sendPlan(ToolProposal::systemPrompt(), text, QUuid::createUuid().toString(QUuid::WithoutBraces))) {
            append("error", "No se pudo solicitar la siguiente propuesta al motor.");
            finishAgent();
        }
        updateSend();
    }
    void handlePlan(const QString &text) {
        if (!agentActive_) return;
        const auto proposal = ToolProposal::parse(text);
        if (!proposal.valid) {
            append("error", "No se ejecutó ninguna herramienta: " + proposal.error);
            finishAgent(); return;
        }
        if (proposal.final) {
            appendAnswer(proposal.text);
            finishAgent(); return;
        }
        const auto signature = QJsonDocument(QJsonObject{{"tool", proposal.name}, {"args", proposal.args}}).toJson(QJsonDocument::Compact);
        if (agentSignatures_.contains(signature)) {
            append("error", "El modelo repitió una herramienta ya ejecutada; se detuvo el agente.");
            finishAgent(); return;
        }
        const auto path = proposal.args.value("path").toString();
        QMessageBox confirm(QMessageBox::Question, "Confirmar herramienta",
                            "Julia propone «" + proposal.name + "».\nProyecto: " + projectRoot_ + "\nRuta: " + path,
                            QMessageBox::Yes | QMessageBox::No, this);
        confirm.setDefaultButton(QMessageBox::No);
        if (proposal.name == "fs.create") confirm.setDetailedText(proposal.args.value("content").toString());
        if (confirm.exec() != QMessageBox::Yes) {
            append("error", "Herramienta cancelada por el usuario.");
            finishAgent(); return;
        }
        agentSignatures_.insert(signature);
        FileTools::Result result;
        if (proposal.name == "fs.list") result = FileTools::listDirectory(projectRoot_, path);
        else if (proposal.name == "fs.read") result = FileTools::readFile(projectRoot_, path);
        else result = FileTools::createFile(projectRoot_, path, proposal.args.value("content").toString());
        if (!append(result.ok ? "tool" : "error", proposal.name + " · " + result.text)) { finishAgent(); return; }
        if (agentFast_) {
            appendAnswer(result.ok ? "Listo. " + result.text : "No se pudo completar: " + result.text);
            finishAgent();
            return;
        }
        agentSteps_.append(QJsonObject{{"tool", proposal.name}, {"ok", result.ok}, {"resultado", result.text.left(8000)}});
        requestPlan();
    }
    void toggleDictation() {
        if (dictation_.state() != QProcess::NotRunning) {
            dictation_.write("stop\n");
            dictation_.closeWriteChannel();
            dictationButton_->setEnabled(false);
            status_->setText("Terminando el dictado…");
            return;
        }
        status_->setText("Escuchando… Pulsa Terminar dictado cuando acabes.");
        dictation_.start(QCoreApplication::applicationDirPath() + "/julia-dictate", QStringList{});
    }
    void showAvatar(const QString &asset, const QString &description) {
        if (avatar_->property("asset").toString() == asset) return;
        avatar_->setProperty("asset", asset);
        avatar_->setAccessibleName(description);
        const auto ratio = avatar_->devicePixelRatioF();
        auto image = QPixmap(QStringLiteral(":/julia/") + asset).scaled(avatar_->size() * ratio, Qt::KeepAspectRatio,
                                                       Qt::SmoothTransformation);
        image.setDevicePixelRatio(ratio);
        avatar_->setPixmap(image);
    }
    void updateAvatar() {
        if (dictation_.state() == QProcess::Running) { showAvatar("listening", "Julia escucha el dictado"); return; }
        switch (backend_.activity()) {
        case Backend::Activity::Offline: showAvatar("offline", "Julia está desconectada"); break;
        case Backend::Activity::Loading: showAvatar("app", "Julia está cargando"); break;
        case Backend::Activity::Ready: showAvatar("ready", "Julia está lista"); break;
        case Backend::Activity::Generating: showAvatar("thinking", "Julia está generando"); break;
        case Backend::Activity::Indexing: showAvatar("working", "Julia está indexando el proyecto"); break;
        }
    }
    void showDraft(const QString &text, bool thinking) {
        if (!draftRow_ || !draftReply_) return;
        draftReply_->setText(text);
        const auto asset = thinking ? "avatar-thinking" : "avatar";
        draftAvatar_->setPixmap(QPixmap(QStringLiteral(":/julia/") + asset).scaled(34, 34, Qt::KeepAspectRatio,
                                                                  Qt::SmoothTransformation));
        draftRow_->show();
    }
    void hideDraft() {
        partialReply_.clear();
        if (draftRow_) draftRow_->hide();
        if (draftReply_) draftReply_->clear();
    }
    void updateSend() {
        if (!backend_.busy()) hideDraft();
        updateAvatar();
        updateEngineMenu();
        const bool available = store_ && !backend_.busy() && !agentActive_;
        const bool dictating = dictation_.state() != QProcess::NotRunning;
#ifdef JULIA_UI_MV2
        importMv2_->setEnabled(available && !dictating);
        searchMv2_->setEnabled(available && !dictating);
        exportMv2_->setEnabled(available && !dictating);
#endif
        send_->setEnabled(available && backend_.canSend() && !dictating);
        dictationButton_->setText(dictating ? "Terminar dictado" : "Dictar");
        dictationButton_->setEnabled(dictating || available);
        conversations_->setEnabled(available);
        newConversation_->setEnabled(available);
        renameConversation_->setEnabled(available);
        importMvp_->setEnabled(available);
        forgetMemory_->setEnabled(available && !dictating && !store_->memory().isEmpty());
        shareMemory_->setEnabled(available);
        imageButton_->setEnabled(available);
        folderButton_->setEnabled(available);
        readButton_->setEnabled(available);
        createButton_->setEnabled(available);
        indexButton_->setEnabled(available && backend_.supportsIndexing());
        agentButton_->setEnabled(available);
        modelsButton_->setEnabled(!backend_.busy() && !agentActive_ && backend_.activity() != Backend::Activity::Loading);
        cancelButton_->setEnabled(backend_.busy());
    }
    Backend backend_;
    QMenu *engineMenu_ = nullptr;
    QMenu *deviceMenu_ = nullptr;
    QString engineName_ = "inference-engine";
    std::unique_ptr<Conversations> store_;
    QComboBox *conversations_ = nullptr;
    QAction *newConversation_ = nullptr;
    QAction *renameConversation_ = nullptr;
    QAction *importMvp_ = nullptr;
    QAction *forgetMemory_ = nullptr;
    QAction *shareMemory_ = nullptr;
    QPushButton *imageButton_ = nullptr;
    QPushButton *dictationButton_ = nullptr;
    QProcess dictation_;
    QAction *folderButton_ = nullptr;
    QAction *readButton_ = nullptr;
    QAction *createButton_ = nullptr;
    QAction *indexButton_ = nullptr;
    QString projectRoot_;
    QAction *agentButton_ = nullptr;
    QAction *cancelButton_ = nullptr;
#ifdef JULIA_UI_MV2
    QAction *importMv2_ = nullptr;
    QAction *searchMv2_ = nullptr;
    QAction *exportMv2_ = nullptr;
    QVector<Mv2Conversation> pendingMv2Conversations_;
#endif
    QAction *modelsButton_ = nullptr;
    QAction *speechAction_ = nullptr;
    QProcess speech_;
    bool agentActive_ = false;
    bool primePending_ = false;
    QSet<QString> primedConversations_;
    bool agentFast_ = false;
    QString agentTask_;
    QJsonArray agentSteps_;
    QSet<QByteArray> agentSignatures_;
    QTextBrowser *history_ = nullptr;
    QPlainTextEdit *input_ = nullptr;
    QPushButton *send_ = nullptr;
    QLabel *status_ = nullptr;
    QString partialReply_;
    QWidget *draftRow_ = nullptr;
    QLabel *draftAvatar_ = nullptr;
    QLabel *draftReply_ = nullptr;
    QLabel *avatar_ = nullptr;
    QElapsedTimer turnTimer_;
    qint64 firstVisibleMs_ = -1;
    QLabel *metrics_ = nullptr;
    bool expandThinking_ = false;
    QSet<QString> thinkingOverrides_;
};

int main(int argc, char **argv) {
    QApplication app(argc, argv);
    QApplication::setApplicationName("Julia");
    QApplication::setWindowIcon(QIcon(":/julia/app"));
    ChatWindow window;
    window.show();
    return app.exec();
}
