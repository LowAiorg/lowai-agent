#include "backend.h"
#include "conversations.h"
#include "message_content.h"
#include "file_tools.h"
#include "tool_proposal.h"
#include "agent_tools.h"
#include "model_dialog.h"
#ifdef GENESYS_UI_MV2
#include "mv2_writer.h"
#include "mv2_preflight.h"
#include "mv2_search.h"
#endif

#include <QAction>
#include <QElapsedTimer>
#include <QTimer>
#include <QTextCursor>
#include <QAbstractTextDocumentLayout>
#include <QResizeEvent>
#include <QActionGroup>
#include <QApplication>
#include <QComboBox>
#include <QCheckBox>
#include <QBuffer>
#include <QDateTime>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDir>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QInputDialog>
#include <QImageReader>
#include <QKeyEvent>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QEventLoop>
#include <QLabel>
#include <QLineEdit>
#include <QLocale>
#include <QHelpEvent>
#include <QMenuBar>
#include <QToolTip>
#include <QMessageBox>
#include <QProgressDialog>
#include <QProcess>
#include <QRegularExpression>
#include <QPixmap>
#include <QPainter>
#include <QPainterPath>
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

// QMenu supports action tooltips directly. The menu bar needs to look up
// the title under the pointer and limit the tooltip to its rectangle.
class GenesysMenuBar : public QMenuBar {
protected:
    bool event(QEvent *event) override {
        if (event->type() != QEvent::ToolTip) return QMenuBar::event(event);
        auto *help = static_cast<QHelpEvent *>(event);
        if (auto *action = actionAt(help->pos())) {
            QToolTip::showText(help->globalPos(), action->toolTip(), this, actionGeometry(action));
        } else {
            QToolTip::hideText();
            event->ignore();
        }
        return true;
    }
};

class ChatWindow : public QWidget {
public:
    ChatWindow() {
        setWindowTitle("Genesys Desktop Agent");
        resize(900, 760);
        setMinimumSize(360, 460);
        setObjectName("window");
        auto *root = new QVBoxLayout(this);
        root->setContentsMargins(22, 22, 22, 22);
        root->setSpacing(14);
        auto *menuBar = new GenesysMenuBar;
        root->setMenuBar(menuBar);
        auto addMenu = [](auto *parent, const QString &title, const QString &tip) {
            auto *menu = parent->addMenu(title);
            menu->setToolTipsVisible(true);
            menu->menuAction()->setToolTip(tip);
            return menu;
        };
        auto *chatMenu = addMenu(menuBar, "&Conversación", "Gestiona tus chats y los datos que recuerda Genesys Desktop Agent.");
        auto *engineMenu = addMenu(menuBar, "&Motor", "Elige el modelo y dónde se ejecuta.");
        auto *projectMenu = addMenu(menuBar, "&Proyecto", "Trabaja con archivos de una carpeta local.");
        auto *viewMenu = addMenu(menuBar, "&Vista y voz", "Configura cómo ver y escuchar las respuestas.");
        auto *helpMenu = addMenu(menuBar, "&Ayuda", "Consulta los primeros pasos y la versión de Genesys Desktop Agent.");
        auto addAction = [this](QMenu *menu, const QString &label, QStyle::StandardPixmap icon,
                                const QString &tip) {
            auto *action = menu->addAction(style()->standardIcon(icon), label);
            action->setToolTip(tip);
            return action;
        };
        newConversation_ = addAction(chatMenu, "&Nueva conversación", QStyle::SP_FileIcon,
            "Empieza un chat vacío y conserva el anterior en la lista.");
        newConversation_->setShortcut(QKeySequence::New);
        renameConversation_ = addAction(chatMenu, "&Renombrar…", QStyle::SP_FileDialogDetailedView,
            "Cambia el nombre de la conversación actual.");
        importMvp_ = addAction(chatMenu, "&Importar conversaciones…", QStyle::SP_DialogOpenButton,
            "Copia conversaciones de la versión anterior de Genesys Desktop Agent sin modificar los originales.");
        chatMenu->addSeparator();
        forgetMemory_ = addAction(chatMenu, "&Olvidar memoria de este chat…", QStyle::SP_DialogResetButton,
            "Deja de usar los datos recordados de este chat. Los mensajes se conservan.");
        forgetMemory_->setObjectName("forget-memory");
        connect(forgetMemory_, &QAction::triggered, this, [this] { forgetConversationMemory(); });
        shareMemory_ = addAction(chatMenu, "Compartir &memoria entre chats", QStyle::SP_DriveNetIcon,
            "Permite a Genesys Desktop Agent usar datos recordados en otros chats de este equipo.");
        shareMemory_->setObjectName("share-memory");
        shareMemory_->setCheckable(true);
        connect(shareMemory_, &QAction::toggled, this, [this](bool enabled) {
            QSettings saved(previewDirectory() + "/settings.ini", QSettings::IniFormat);
            saved.setValue("memory/shared", enabled);
            status_->setText(enabled ? "Memoria compartida entre conversaciones activada."
                                     : "Memoria compartida entre conversaciones desactivada.");
        });
#ifdef GENESYS_UI_MV2
        chatMenu->addSeparator();
        importMv2_ = addAction(chatMenu, "Re&tomar chat desde MV2…", QStyle::SP_DialogOpenButton,
            "Abre una conversación guardada en un archivo de memoria MV2.");
        importMv2_->setObjectName("import-mv2");
        connect(importMv2_, &QAction::triggered, this, [this] { resumeMv2(); });
        searchMv2_ = addAction(chatMenu, "&Buscar en MV2…", QStyle::SP_FileDialogContentsView,
            "Busca conversaciones dentro de un archivo MV2 sin abrirlas en el chat.");
        searchMv2_->setObjectName("search-mv2");
        connect(searchMv2_, &QAction::triggered, this, [this] { searchMv2(); });
        exportMv2_ = addAction(chatMenu, "&Exportar chat a MV2…", QStyle::SP_DialogSaveButton,
            "Guarda el texto visible del chat en un archivo MV2 para retomarlo más tarde.");
        exportMv2_->setObjectName("export-mv2");
        connect(exportMv2_, &QAction::triggered, this, [this] { exportConversationMv2(); });
        chatMenu->addSeparator();
        learnBooks_ = addAction(chatMenu, "Aprender &libros (C/Python)…", QStyle::SP_DialogOpenButton,
            "Descarga libros de C o Python y los guarda en la memoria Memvid para usarlos en el chat.");
        learnBooks_->setObjectName("learn-books");
        connect(learnBooks_, &QAction::triggered, this, [this] { learnBooks(); });
        searchMemvid_ = addAction(chatMenu, "Buscar en memoria &Memvid…", QStyle::SP_FileDialogContentsView,
            "Busca fragmentos recuperados de la memoria documental Memvid.");
        searchMemvid_->setObjectName("search-memvid");
        connect(searchMemvid_, &QAction::triggered, this, [this] { searchMemvid(); });
        reindexMemvid_ = addAction(chatMenu, "&Reindexar memoria Memvid", QStyle::SP_BrowserReload,
            "Reconstruye el índice de búsqueda desde los segmentos de conocimiento MV2.");
        reindexMemvid_->setObjectName("reindex-memvid");
        connect(reindexMemvid_, &QAction::triggered, this, [this] { reindexMemvid(); });
#endif
        modelsButton_ = addAction(engineMenu, "&Modelos…", QStyle::SP_DriveHDIcon,
            "Elige un modelo local o descarga uno del catálogo.");
        engineMenu_ = addMenu(engineMenu, "Motor de &inferencia",
            "Selecciona el programa que ejecuta el modelo local.");
        engineMenu_->setObjectName("inference-engine-menu");
        engineMenu_->setIcon(style()->standardIcon(QStyle::SP_ComputerIcon));
        auto *engines = new QActionGroup(this);
        for (const auto &name : {QStringLiteral("llama.cpp"), QStringLiteral("inference-engine")}) {
            if (engineExecutable(name).isEmpty()) continue;
            auto *action = addAction(engineMenu_, name, QStyle::SP_ComputerIcon,
                name == "llama.cpp" ? "Ejecuta el modelo con la biblioteca llama.cpp."
                                    : "Usa el motor de Genesys Desktop Agent y permite elegir el dispositivo de cálculo.");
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
        deviceMenu_ = addMenu(engineMenu, "Di&spositivo",
            "Elige CPU, GPU o selección automática para el motor propio de Genesys Desktop Agent.");
        deviceMenu_->setObjectName("inference-device-menu");
        auto *devices = new QActionGroup(this);
        for (const auto &item : {std::tuple{"CPU cuantizada", "cpu", "backend-cpu",
                                            "Ejecuta el modelo con el procesador del equipo."},
                                 std::tuple{"OpenCL (GPU Intel)", "opencl_gen9", "backend-opencl",
                                            "Usa la gráfica Intel. Requiere un controlador OpenCL compatible."},
                                 std::tuple{"Automático", "auto", "backend-auto",
                                            "Deja que Genesys Desktop Agent elija según el modelo y los dispositivos disponibles."}}) {
            auto *action = deviceMenu_->addAction(std::get<0>(item));
            action->setObjectName(std::get<2>(item));
            action->setToolTip(std::get<3>(item));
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
        engineMenu->addSeparator();
        auto *retry = addAction(engineMenu, "&Reintentar inicio", QStyle::SP_BrowserReload,
            "Vuelve a iniciar el motor si no ha podido cargar el modelo.");
        cancelButton_ = addAction(engineMenu, "&Detener tarea", QStyle::SP_BrowserStop,
            "Detiene la tarea que está ejecutando el motor.");
        connect(cancelButton_, &QAction::triggered, this, [this] { backend_.cancel(); });
        connect(retry, &QAction::triggered, this, [this] { backend_.start(backendPath()); });
        folderButton_ = addAction(projectMenu, "&Elegir carpeta…", QStyle::SP_DirOpenIcon,
            "Elige la carpeta del proyecto y muestra su contenido en el chat.");
        folderButton_->setObjectName("select-project");
        readButton_ = addAction(projectMenu, "&Leer archivo…", QStyle::SP_FileDialogContentsView,
            "Muestra en el chat el contenido de un archivo del proyecto.");
        createButton_ = addAction(projectMenu, "&Crear archivo…", QStyle::SP_DialogSaveButton,
            "Escribe un archivo nuevo en el proyecto tras confirmar su ruta y contenido.");
        indexButton_ = addAction(projectMenu, "&Indexar proyecto", QStyle::SP_FileDialogListView,
            "Prepara los archivos del proyecto para buscar fragmentos relacionados con tus preguntas.");
        indexButton_->setObjectName("index-project");
        projectMenu->addSeparator();
        agentButton_ = addAction(projectMenu, "&Modo herramientas", QStyle::SP_ComputerIcon,
            "Permite que Genesys Desktop Agent proponga operaciones sobre archivos. Tú confirmas cada operación.");
        agentButton_->setObjectName("tool-mode");
        agentButton_->setCheckable(true);
        agentPermissionsButton_ = addAction(projectMenu, "&Permisos del agente…", QStyle::SP_FileDialogDetailedView,
            "Elige qué herramientas puede usar el modo agente y configura el servidor MCP opcional.");
        agentPermissionsButton_->setObjectName("agent-permissions");
        connect(agentPermissionsButton_, &QAction::triggered, this, [this] { showAgentPermissions(); });
        speechAction_ = addAction(viewMenu, "&Leer respuestas en voz alta", QStyle::SP_MediaVolume,
            "Lee las respuestas nuevas en español mediante Speech Dispatcher.");
        speechAction_->setObjectName("speak-answers");
        speechAction_->setCheckable(true);
        speech_.setStandardOutputFile(QProcess::nullDevice());
        speech_.setStandardErrorFile(QProcess::nullDevice());
        connect(&speech_, &QProcess::errorOccurred, this, [this](QProcess::ProcessError error) {
            if (error == QProcess::FailedToStart) speechFailed();
        });
        connect(&speech_, qOverload<int, QProcess::ExitStatus>(&QProcess::finished),
                this, [this](int code, QProcess::ExitStatus result) {
            if (code != 0 || result == QProcess::CrashExit) speechFailed();
        });
        showThinking_ = addAction(viewMenu, "&Desplegar razonamiento", QStyle::SP_ArrowDown,
            "Muestra u oculta los pasos de razonamiento que el modelo incluya en sus respuestas.");
        showThinking_->setCheckable(true);
        showThinking_->setObjectName("show-thinking");
        connect(showThinking_, &QAction::toggled, this, [this](bool show) {
            expandThinking_ = show;
            thinkingOverrides_.clear();
            render(true);
        });

        auto *guide = addAction(helpMenu, "&Ayuda completa", QStyle::SP_DialogHelpButton,
            "Abre la ayuda extensa: modelos, comandos /..., memoria Memvid, proyectos, voz y solución de problemas.");
        guide->setObjectName("quick-help");
        guide->setShortcut(QKeySequence::HelpContents);
        connect(guide, &QAction::triggered, this, [this] { showHelp(); });
        auto *about = addAction(helpMenu, "&Acerca de Genesys Desktop Agent", QStyle::SP_MessageBoxInformation,
            "Consulta la versión de la aplicación.");
        about->setObjectName("about-genesys-da");
        connect(about, &QAction::triggered, this, [this] {
            showInfo("Acerca de Genesys Desktop Agent", QString("<h2>Genesys Desktop Agent</h2><p>Versión %1</p>"
                "<p>Asistente de inteligencia artificial local.</p>").arg(GENESYS_VERSION));
        });

        auto *heading = new QHBoxLayout;
        avatar_ = new QLabel;
        avatar_->setObjectName("avatar");
        avatar_->setAlignment(Qt::AlignCenter);
        avatar_->setFixedSize(108, 108);
        auto *titles = new QVBoxLayout;
        auto *title = new QLabel("Genesys Desktop Agent"); title->setObjectName("title");
        status_ = new QLabel("Preparando Genesys Desktop Agent…");
        status_->setObjectName("status");
        status_->setTextFormat(Qt::PlainText);
        status_->setWordWrap(true);
        titles->addWidget(title);
        titles->addWidget(status_);
        heading->addWidget(avatar_);
        heading->addLayout(titles, 1);
        auto *stop = new QPushButton(cancelButton_->icon(), "Detener");
        stop->setToolTip(cancelButton_->toolTip());
        connect(stop, &QPushButton::clicked, cancelButton_, &QAction::trigger);
        connect(cancelButton_, &QAction::changed, stop, [stop, this] {
            stop->setVisible(cancelButton_->isEnabled());
        });
        heading->addWidget(stop);
        root->addLayout(heading);

        conversations_ = new QComboBox;
        conversations_->setToolTip("Vuelve a una conversación guardada.");
        conversations_->setAccessibleName("Conversaciones");
        root->addWidget(conversations_);
        history_ = new QTextBrowser;
        history_->setOpenLinks(false);
        connect(history_, &QTextBrowser::anchorClicked, this, [this](const QUrl &url) {
            if (url.scheme() == "genesys-da-live" && draftStart_ >= 0) {
                liveExpanded_ = !liveExpanded_;
                refreshDraft();
                return;
            }
            if (url.scheme() != "genesys-da-thinking") return;
            const auto id = url.path();
            if (!thinkingOverrides_.remove(id)) thinkingOverrides_.insert(id);
            render(true);
        });
        history_->setObjectName("history");
        history_->setAccessibleName("Conversación");
        root->addWidget(history_, 1);
        const char *stateAssets[] = {"thinking", "thinking", "thinking", "found"};
        for (int i = 0; i < 4; ++i) {
            const int pixels = qRound(60 * devicePixelRatioF());
            auto icon = QPixmap(QStringLiteral(":/genesys-da/") + stateAssets[i])
                            .scaledToWidth(pixels, Qt::SmoothTransformation)
                            .toImage()
                            .convertToFormat(QImage::Format_ARGB32_Premultiplied);
            history_->document()->addResource(QTextDocument::ImageResource,
                QUrl(QString("genesys-da-state:%1").arg(i)), icon);
        }
        // Coalesce fast streams. Avatars signal activity, never estimated progress.
        draftTimer_.setInterval(100);
        connect(&draftTimer_, &QTimer::timeout, this, [this] {
            if (draftDirty_ || draftFrame_ != currentFrame()) refreshDraft();
        });
        connect(&backend_, &Backend::answerDelta, this, [this](const QString &piece) {
            if (!turnTimer_.isValid()) return;
            partialReply_ += piece;
            draftDirty_ = true;
            if (firstVisibleMs_ >= 0 || QStringLiteral("<think>").startsWith(partialReply_.trimmed())) return;
            if (MessageContent::splitModelReply(partialReply_).answer.trimmed().isEmpty()) return;
            firstVisibleMs_ = turnTimer_.elapsed();
            showAvatar("found", "Genesys Desktop Agent está mostrando el resultado");
            refreshDraft();
        });
        auto *composer = new QHBoxLayout;
        auto *editor = new MessageEditor;
        editor->sendMessage = [this] { submit(); };
        input_ = editor;
        input_->setPlaceholderText("Escribe un mensaje o un comando (/ayuda, /learn python)…");
        input_->setToolTip("Intro para enviar; Mayús+Intro para una línea nueva. Escribe /ayuda para ver todos los comandos.");
        input_->setAccessibleName("Mensaje");
        input_->setMaximumHeight(100);
        send_ = new QPushButton("Enviar"); send_->setObjectName("send");
        send_->setToolTip("Envía el mensaje a Genesys Desktop Agent con Intro.");
        imageButton_ = new QPushButton("Imagen");
        imageButton_->setToolTip("Añadir imagen a la conversación; el modelo actual no puede analizarla");
        dictationButton_ = new QPushButton(style()->standardIcon(QStyle::SP_MediaPlay), "Dictar");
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
        metrics_->setToolTip("Los tokens generados incluyen el razonamiento del modelo. "
                             "La primera respuesta cuenta desde que envías el mensaje hasta que aparece texto de respuesta.");
        metrics_->setTextFormat(Qt::PlainText);
        metrics_->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
        metrics_->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Minimum);
        root->addWidget(metrics_);
        setStyleSheet(R"(
            QWidget#window { background: #141721; }
            QLabel#avatar { background: white; border-radius: 12px; }
            QLabel#title { color: #f7f5ff; font-size: 30px; font-weight: bold; }
            QLabel#status, QLabel#metrics { color: #acb6ce; font-size: 13px; }
            QMenuBar, QMenu { background: #202536; color: #eef0ff; }
            QMenuBar::item { padding: 8px 12px; }
            QMenu::item { padding: 8px 26px; }
            QMenuBar::item:selected, QMenu::item:selected { background: #38385a; }
            QMenu::separator { height: 1px; background: #414960; margin: 4px 12px; }
            QToolTip { color: #f7f5ff; background: #292f45; border: 1px solid #8578bb; padding: 6px; }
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
            auto base = qEnvironmentVariable("GENESYS_HOME");
            if (base.isEmpty()) base = QDir::homePath() + "/.local/share/genesys-da";
            auto directory = qEnvironmentVariable("GENESYS_MODEL_DIR");
            if (directory.isEmpty()) directory = QDir(base).filePath("models");
            QSettings savedModel(previewDirectory() + "/settings.ini", QSettings::IniFormat);
            auto currentModel = qEnvironmentVariable("GENESYS_CPP_MODEL");
            if (currentModel.isEmpty()) currentModel = savedModel.value("engine/model").toString();
            ModelDialog dialog(modelDownloaderPath(), directory, backend_.canChooseModel(),
                               backend_.preferredBackend(), this);
            dialog.setCurrentModelPath(currentModel);
            if (engineName_ != "inference-engine") dialog.useCpuOnly();
            bool attempted = false;
            bool applied = true;
            connect(&dialog, &ModelDialog::modelSelected, this,
                    [this, &dialog, &attempted, &applied](const QString &path) {
                attempted = true;
                applied = applyModelSelection(path, dialog.selectedBackend());
            });
            showAvatar("waiting", "Genesys Desktop Agent está en espera");
            dialog.exec();
            if (attempted && !applied)
                QMessageBox::warning(this, "Modelo",
                    "No se pudo activar el modelo seleccionado. Comprueba que el archivo GGUF existe y que el motor está disponible; después vuelve a intentarlo.");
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
            responseAvatar_.clear();
            refreshConversations(); render();
            primePending_ = true;
            primeActiveConversation();
            updateAvatar();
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
                responseAvatar_.clear();
                render();
                primePending_ = true;
                primeActiveConversation();
                updateAvatar();
            }
        });
        connect(&backend_, &Backend::statusChanged, status_, &QLabel::setText);
        connect(&backend_, &Backend::stateChanged, this, [this] { updateSend(); });
        connect(&backend_, &Backend::memoryRecalled, this, [this] {
            setMetrics("Memoria de esta conversación · 0 tokens generados");
        });
        connect(&backend_, &Backend::memoryUpdated, this, [this](const QJsonObject &memory) {
            if (!store_) return;
            QString error;
            if (!store_->setMemory(memory, &error))
                status_->setText("No se pudo guardar la memoria: " + error);
        });
#ifdef GENESYS_UI_MV2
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
            const QLocale locale;
            auto detail = QString("%1 tokens generados · %2 tokens/s")
                .arg(locale.toString(tokens), locale.toString(rate, 'f', 1));
            if (prompt > 0) detail += QString(" · entrada %1 s · caché %2/%3")
                .arg(locale.toString(prefill, 'f', 2), locale.toString(cached), locale.toString(prompt));
            if (reason == "length") detail += " · límite de tokens alcanzado";
            setMetrics(detail);
        });
        connect(&backend_, &Backend::generationCancelled, this, [this] {
            hideDraft();
            if (turnTimer_.isValid()) turnTimer_.invalidate();
            setMetrics("Generación detenida.");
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
                setMetrics(QString("Total %1 s · %2\n%3")
                    .arg(QLocale().toString(elapsed / 1000.0, 'f', 2), firstLabel, metrics_->text()));
                turnTimer_.invalidate();
            }
            hideDraft();
            appendAnswer(text);
        });
        connect(&backend_, &Backend::stateChanged, this, [this] {
            primeActiveConversation();
        });
        connect(&backend_, &Backend::requestFailed, this, [this](const QString &text) {
#ifdef GENESYS_UI_MV2
            pendingMv2Conversations_.clear();
#endif
            primePending_ = false;
            hideDraft();
            turnTimer_.invalidate();
            append("error", text);
            finishAgent();
        });
        connect(&backend_, &Backend::planReceived, this, [this](const QString &text) { handlePlan(text); });
        connect(&backend_, &Backend::indexCompleted, this, [this](const QString &text) { append("tool", text); });
        QSettings saved(previewDirectory() + "/settings.ini", QSettings::IniFormat);
        const auto requestedEngine = qEnvironmentVariable("GENESYS_ENGINE",
            saved.value("engine/implementation", "inference-engine").toString());
        if (!engineExecutable(requestedEngine).isEmpty()) engineName_ = requestedEngine;
        load();
        updateSend();
        {
            const QSignalBlocker blocker(shareMemory_);
            shareMemory_->setChecked(saved.value("memory/shared", false).toBool());
        }
        loadAgentPermissions(saved);
        const auto environmentBackend = qEnvironmentVariable("GENESYS_INFERENCE_BACKEND", qEnvironmentVariable("GENESYS_IH_BACKEND")).trimmed();
        backend_.setPreferredBackend(environmentBackend.isEmpty()
                                         ? saved.value("engine/backend", "cpu").toString()
                                         : environmentBackend);
        updateDeviceMenu();
        const auto environmentModel = qEnvironmentVariable("GENESYS_CPP_MODEL");
        const auto savedModel = saved.value("engine/model").toString();
        if (environmentModel.isEmpty() && !savedModel.isEmpty() && QFileInfo::exists(savedModel))
            backend_.setInitialModel(savedModel);
        else if (environmentModel.isEmpty())
            prepareFirstModel(saved, environmentModel, savedModel);
        backend_.setIndexDirectory(previewDirectory() + "/index");
        backend_.setKnowledgeDirectory(memvidDirectory());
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
    bool applyModelSelection(const QString &path, const QString &backend = {}) {
        if (path.isEmpty() || !QFileInfo(path).isFile()) {
            status_->setText("No se encontró el archivo del modelo: " + path);
            return false;
        }
        if (!backend.isEmpty() && engineName_ == "inference-engine")
            backend_.setPreferredBackend(backend);
        if (!backend_.switchModel(path)) {
            status_->setText("No se pudo cambiar de modelo. Espera a que termine la tarea actual y vuelve a intentarlo.");
            return false;
        }
        QSettings saved(previewDirectory() + "/settings.ini", QSettings::IniFormat);
        if (!backend.isEmpty() && engineName_ == "inference-engine")
            saved.setValue("engine/backend", backend);
        saved.setValue("engine/model", QFileInfo(path).absoluteFilePath());
        saved.sync();
        updateDeviceMenu();
        status_->setText("Cambiando a " + QFileInfo(path).completeBaseName() + "…");
        return true;
    }

    static QString helpHtml() {
        return QString(R"HELP(
<html><head><meta charset="utf-8"></head><body style="color:#eef0ff;background:#1b2030;font-family:sans-serif">
<h1 style="color:#d8c8ff">Genesys Desktop Agent · Ayuda completa</h1>
<p><b>Versión %1.</b> Genesys Desktop Agent es un asistente de inteligencia artificial que se ejecuta en tu equipo.
Puedes conversar, elegir modelos GGUF locales, aprender libros y documentación en la memoria Memvid, consultar archivos de un proyecto,
dictar texto y escuchar las respuestas. Las conversaciones, los índices y la memoria se guardan en tu disco local.</p>

<h2 style="color:#c6b7ff">1. Primeros pasos</h2>
<ol>
<li><b>Elige un modelo.</b> Abre <b>Motor → Modelos…</b>. Si es la primera vez, la app intenta descargar un modelo pequeño recomendado.
También puedes seleccionar cualquier modelo del catálogo o abrir un archivo GGUF local.</li>
<li><b>Confirma el modelo.</b> Selecciona una fila de la lista y pulsa <b>Confirmar modelo</b> (o <b>Verificar y usar</b> si quieres comprobar antes el SHA-256 del catálogo).
El motor se reinicia y la barra de estado muestra el modelo activo.</li>
<li><b>Conversa.</b> Escribe tu pregunta y pulsa <b>Intro</b>. Usa <b>Mayús+Intro</b> para añadir una línea nueva sin enviar.</li>
<li><b>Amplía el conocimiento.</b> Escribe <code>/learn python</code> o <code>/learn C 3</code> en el cuadro de mensaje para descargar e indexar libros en Memvid.</li>
<li><b>Consulta tu proyecto.</b> En <b>Proyecto</b> elige una carpeta, indexa su contenido y pregunta sobre los archivos.</li>
<li><b>Pide ayuda cuando quieras.</b> Pulsa <b>F1</b>, abre <b>Ayuda → Ayuda completa</b> o escribe <code>/ayuda</code> en el chat.</li>
</ol>

<h2 style="color:#c6b7ff">2. Modelos: elegir, descargar y cambiar</h2>
<p>El diálogo <b>Motor → Modelos…</b> muestra el catálogo incluido y también los archivos <code>.gguf</code> que ya existan en la carpeta de modelos.
Las filas indican si un modelo está <b>en uso</b>, <b>instalado</b>, <b>local</b> o si hay que descargarlo.</p>
<ul>
<li><b>Descargar:</b> descarga el modelo elegido con verificación de tamaño y SHA-256. No sobrescribe archivos existentes y no publica descargas incompletas.</li>
<li><b>Confirmar modelo:</b> botón principal para activar el modelo ya instalado que hayas seleccionado. Comprueba que el archivo sea GGUF, guarda la ruta en la configuración y reinicia el motor. Funciona incluso si el motor estaba cargando otro modelo o si el archivo no coincide con el catálogo.</li>
<li><b>Verificar y usar:</b> valida el SHA-256 frente al catálogo y después activa el modelo. Úsalo cuando quieras comprobar la integridad de una descarga del catálogo.</li>
<li><b>Abrir GGUF…:</b> abre un archivo GGUF de cualquier carpeta del equipo y lo activa como modelo.</li>
<li><b>Cambiar carpeta…:</b> cambia la carpeta donde se buscan y descargan modelos. Los GGUF de esa carpeta aparecen en la lista al recargarla.</li>
<li><b>Dispositivo:</b> elige <b>CPU cuantizada</b>, <b>OpenCL (GPU Intel)</b> o <b>Automático</b>. La disponibilidad depende de la GPU, del controlador OpenCL y del modelo.</li>
<li><b>Motor de inferencia:</b> <b>inference-engine</b> es el motor propio con selección de dispositivo; <b>llama.cpp</b> usa la biblioteca clásica. El modelo y el dispositivo se conservan al reiniciar.</li>
</ul>
<p><b>Si no cambia el modelo:</b> abre <b>Motor → Modelos…</b>, selecciona el modelo instalado y pulsa <b>Confirmar modelo</b>.
Si el motor está generando o indexando, pulsa <b>Detener tarea</b> o espera a que termine. También puedes escribir <code>/modelos</code> para ver los modelos disponibles y
<code>/modelo nombre-del-modelo</code> o <code>/modelo /ruta/modelo.gguf</code> para cambiarlo desde el chat. Comprueba que el archivo existe,
que es un GGUF válido y que tienes espacio libre suficiente. El modelo activo y el dispositivo se guardan en <code>settings.ini</code>.</p>

<h2 style="color:#c6b7ff">3. Conversación, memoria y archivos MV2</h2>
<ul>
<li><b>Nueva conversación:</b> <b>Conversación → Nueva conversación</b>, <b>Ctrl+N</b> o <code>/nueva</code>. El chat anterior se conserva.</li>
<li><b>Cambiar de conversación:</b> usa la lista desplegable superior. Cada conversación guarda sus mensajes y su memoria.</li>
<li><b>Renombrar:</b> <b>Conversación → Renombrar…</b> o <code>/renombrar Mi proyecto</code>.</li>
<li><b>Limpiar mensajes:</b> <code>/limpiar</code> vacía los mensajes visibles de la conversación actual sin borrar la memoria recordada.</li>
<li><b>Memoria de conversación:</b> el modelo puede recordar datos de la charla (nombre, mascota, viaje, gustos…). <b>Olvidar memoria de este chat</b> deja de usarlos y añade una marca de olvido; los mensajes siguen visibles.</li>
<li><b>Memoria compartida:</b> activa <b>Compartir memoria entre chats</b> o usa <code>/compartir on</code> para reutilizar recuerdos entre conversaciones, respetando los olvidos.</li>
<li><b>Importar conversaciones del MVP:</b> copia conversaciones de la versión anterior sin modificar los originales.</li>
<li><b>MV2:</b> en el menú Conversación puedes <b>Retomar chat desde MV2</b>, <b>Buscar en MV2</b> y <b>Exportar chat a MV2</b>. El formato MV2 conserva título, mensajes y memoria.</li>
<li><b>Razonamiento:</b> en <b>Vista y voz</b> o con <code>/razonamiento</code> puedes desplegar u ocultar los pasos internos que emita el modelo.</li>
<li><b>Métricas:</b> la línea inferior muestra tokens generados, velocidad y caché; los avatares indican si el asistente piensa, espera o ha encontrado un resultado.</li>
</ul>

<h2 style="color:#c6b7ff">4. Comandos de chat (empiezan por /)</h2>
<p>Escribe el comando en el mismo cuadro de mensaje y pulsa <b>Intro</b>. No se envía al modelo: Genesys Desktop Agent lo ejecuta y muestra el resultado en el chat.
Los comandos no distinguen mayúsculas y aceptan alias en español e inglés. Los textos entre <code>&lt;...&gt;</code> son obligatorios y los que van entre <code>[...]</code> son opcionales.
Si un comando falla, el motivo aparece en el chat y en la barra de estado.</p>
<table border="1" cellspacing="0" cellpadding="6" width="100%">
<tr style="background:#333a51">
<th align="left" width="26%">Comando y uso</th>
<th align="left" width="15%">Alias</th>
<th align="left" width="29%">Qué hace</th>
<th align="left" width="30%">Ejemplos de uso</th>
</tr>
<tr>
<td><code>/ayuda</code></td>
<td><code>/help</code><br><code>/comandos</code><br><code>/?</code></td>
<td>Abre esta ayuda completa con todos los comandos, su uso y ejemplos.</td>
<td><code>/ayuda</code><br><code>/help</code></td>
</tr>
<tr>
<td><code>/learn &lt;lenguaje&gt; [límite]</code></td>
<td><code>/download-books</code><br><code>/aprender</code></td>
<td>Descarga libros y documentación del lenguaje y los indexa en Memvid y MV2. <b>límite</b> opcional de 1 a 20 recursos; por defecto 3. Acepta alias como <code>py</code>, <code>c</code>, <code>cpp</code>, <code>js</code>, <code>ts</code>.</td>
<td><code>/learn python</code><br><code>/learn py 2</code><br><code>/learn C 3</code><br><code>/learn cpp 1</code><br><code>/download-books python 5</code><br><code>/aprender javascript 2</code></td>
</tr>
<tr>
<td><code>/buscar &lt;consulta&gt;</code></td>
<td><code>/search</code><br><code>/memvid &lt;consulta&gt;</code></td>
<td>Busca fragmentos en la memoria Memvid y muestra la fuente y el texto recuperado.</td>
<td><code>/buscar diccionario en Python</code><br><code>/search listas enlazadas</code><br><code>/memvid punteros en C</code></td>
</tr>
<tr>
<td><code>/memoria</code></td>
<td><code>/memvid</code> sin consulta<br><code>/stats</code></td>
<td>Muestra el estado de la memoria Memvid (entradas y segmentos MV2) y del motor.</td>
<td><code>/memoria</code><br><code>/memvid</code><br><code>/stats</code></td>
</tr>
<tr>
<td><code>/reindex</code></td>
<td><code>/reindexar</code></td>
<td>Reconstruye <code>knowledge_index.jsonl</code> desde los segmentos <code>knowledge/*.mv2</code> y el manifiesto.</td>
<td><code>/reindex</code><br><code>/reindexar</code></td>
</tr>
<tr>
<td><code>/lenguajes</code></td>
<td><code>/languages</code><br><code>/books</code><br><code>/libros</code></td>
<td>Lista los lenguajes disponibles del catálogo de libros gratuitos. La primera vez puede necesitar internet para actualizar el catálogo.</td>
<td><code>/lenguajes</code><br><code>/languages</code><br><code>/books</code></td>
</tr>
<tr>
<td><code>/modelos</code></td>
<td><code>/models</code></td>
<td>Lista los modelos GGUF locales encontrados y marca el que está en uso.</td>
<td><code>/modelos</code><br><code>/models</code></td>
</tr>
<tr>
<td><code>/modelo</code><br><code>/modelo actual</code><br><code>/modelo abrir</code><br><code>/modelo &lt;id|ruta&gt;</code></td>
<td><code>/model</code></td>
<td>Sin argumentos o con <code>actual</code> muestra el modelo activo; con <code>abrir</code> abre el diálogo de modelos; con un id del catálogo o una ruta GGUF cambia de modelo y guarda la elección.</td>
<td><code>/modelo</code><br><code>/modelo actual</code><br><code>/modelo abrir</code><br><code>/modelo qwen2.5-coder-0.5b</code><br><code>/modelo /home/usuario/modelos/llama-3.2-1b.gguf</code></td>
</tr>
<tr>
<td><code>/nueva</code></td>
<td><code>/new</code><br><code>/nuevo</code></td>
<td>Crea una conversación nueva y conserva la anterior.</td>
<td><code>/nueva</code><br><code>/new</code></td>
</tr>
<tr>
<td><code>/limpiar</code></td>
<td><code>/clear</code></td>
<td>Vacía los mensajes de la conversación actual y conserva su memoria.</td>
<td><code>/limpiar</code><br><code>/clear</code></td>
</tr>
<tr>
<td><code>/renombrar &lt;título&gt;</code></td>
<td><code>/rename</code><br><code>/title</code></td>
<td>Cambia el título de la conversación actual.</td>
<td><code>/renombrar Curso de Python</code><br><code>/renombrar Proyecto web</code></td>
</tr>
<tr>
<td><code>/historial</code></td>
<td><code>/history</code></td>
<td>Lista las conversaciones guardadas e indica cuál está activa.</td>
<td><code>/historial</code><br><code>/history</code></td>
</tr>
<tr>
<td><code>/olvidar</code></td>
<td><code>/forget</code></td>
<td>Olvida los datos recordados de la conversación actual sin borrar los mensajes.</td>
<td><code>/olvidar</code><br><code>/forget</code></td>
</tr>
<tr>
<td><code>/compartir [on|off]</code></td>
<td><code>/share</code></td>
<td>Activa, desactiva o alterna la memoria compartida entre conversaciones.</td>
<td><code>/compartir</code><br><code>/compartir on</code><br><code>/compartir off</code><br><code>/share on</code></td>
</tr>
<tr>
<td><code>/proyecto [ruta]</code></td>
<td><code>/carpeta</code><br><code>/project</code></td>
<td>Muestra la carpeta del proyecto y su contenido, o elige una nueva carpeta.</td>
<td><code>/proyecto</code><br><code>/proyecto /home/usuario/proyecto</code><br><code>/carpeta ~/Documentos/curso</code><br><code>/project .</code></td>
</tr>
<tr>
<td><code>/indexar</code></td>
<td><code>/index</code></td>
<td>Indexa la carpeta del proyecto para recuperar fragmentos al responder.</td>
<td><code>/indexar</code><br><code>/index</code></td>
</tr>
<tr>
<td><code>/voz [on|off]</code></td>
<td><code>/speak</code><br><code>/leer</code></td>
<td>Activa, desactiva o alterna la lectura en voz alta de las respuestas.</td>
<td><code>/voz</code><br><code>/voz on</code><br><code>/voz off</code><br><code>/speak on</code></td>
</tr>
<tr>
<td><code>/razonamiento [on|off]</code></td>
<td><code>/think</code><br><code>/thinking</code></td>
<td>Despliega u oculta el razonamiento del modelo.</td>
<td><code>/razonamiento</code><br><code>/razonamiento on</code><br><code>/razonamiento off</code><br><code>/think off</code></td>
</tr>
<tr>
<td><code>/exportar</code></td>
<td><code>/mv2</code></td>
<td>Exporta la conversación visible a una memoria MV2.</td>
<td><code>/exportar</code><br><code>/mv2</code></td>
</tr>
<tr>
<td><code>/config</code></td>
<td>—</td>
<td>Muestra versión, motor, dispositivo, modelo activo, carpetas de modelos y memoria, proyecto y memoria compartida.</td>
<td><code>/config</code></td>
</tr>
<tr>
<td><code>/estado</code></td>
<td><code>/status</code></td>
<td>Muestra el estado del motor, el modelo listo, la tarea en curso y el resumen de Memvid.</td>
<td><code>/estado</code><br><code>/status</code></td>
</tr>
<tr>
<td><code>/salir</code></td>
<td><code>/exit</code><br><code>/quit</code></td>
<td>Cierra Genesys Desktop Agent.</td>
<td><code>/salir</code><br><code>/exit</code></td>
</tr>
</table>
<p><b>Recuerda:</b> puedes escribir los comandos en mayúsculas o minúsculas (<code>/LEARN Python</code> equivale a <code>/learn python</code>).
Si un comando necesita el motor ocupado, espera a que termine la generación o pulsa <b>Detener tarea</b>. Para ver esta lista en cualquier momento escribe <code>/ayuda</code> o pulsa <b>F1</b>.</p>

<h2 style="color:#c6b7ff">5. Memoria Memvid: libros, búsqueda y MV2</h2>
<p>Memvid integra conocimiento documental en el chat mediante el ejecutable auxiliar <code>genesys-da-memvid</code>, que se instala con la aplicación.
La memoria se guarda en <code>$GENESYS_QT_HOME/memvid</code>; si no defines esa variable, se usa <code>~/.local/share/genesys-da/qt/memvid</code>.</p>
<ul>
<li><b>Aprender libros:</b> <code>/learn python</code>, <code>/learn C</code>, <code>/learn cpp 3</code>, <code>/learn ruby</code>, <code>/learn cobol</code>, <code>/learn javascript</code>, <code>/learn rust</code>, <code>/download-books python 5</code> o el menú <b>Conversación → Aprender libros (C/Python)…</b>.
El catálogo de lenguajes acepta alias como <code>py</code>, <code>c</code>, <code>cpp</code>, <code>js</code>, <code>ts</code> y muchos otros lenguajes de free-programming-books (Ruby, COBOL, JavaScript, Rust, Go, Java, PHP, Kotlin, Swift, Lua, Perl, Haskell, etc.).</li>
<li><b>Qué guarda:</b> descarga recursos HTML, PDF o EPUB, extrae el texto, lo divide en fragmentos y los deduplica por fuente y checksum. Escribe el índice en
<code>knowledge_index.jsonl</code>, los segmentos binarios en <code>knowledge/*.mv2</code> y actualiza <code>manifest.json</code>.</li>
<li><b>Usar lo aprendido:</b> el motor C++ consulta automáticamente <code>GENESYS_CPP_KNOWLEDGE_DIR</code> en cada mensaje. Busca por términos normalizados (sin acentos) y amplía términos técnicos en español a inglés (por ejemplo diccionario → dictionary, puntero → pointer, función → function), selecciona los fragmentos más relevantes y los inyecta justo antes de la pregunta como evidencia no confiable. El prompt pide razonar a partir de esos fragmentos, explicar con palabras propias, citar la fuente y no inventar si el contexto no contiene la respuesta. Por ejemplo, después de <code>/learn python</code>, pregunta «¿Qué biblioteca alternativa a matplotlib se recomienda?» o «¿Qué es un diccionario en Python?».</li>
<li><b>Buscar sin esperar respuesta:</b> <code>/buscar palabra clave</code> o <b>Conversación → Buscar en memoria Memvid…</b> muestra los fragmentos con mayor puntuación.</li>
<li><b>Reindexar:</b> <code>/reindex</code> o <b>Conversación → Reindexar memoria Memvid</b> reconstruye el índice JSONL a partir de los segmentos MV2 si algo quedó desincronizado.</li>
<li><b>Estado:</b> <code>/memoria</code> muestra entradas y segmentos; el menú <b>Buscar en MV2</b> trabaja con conversaciones exportadas aparte.</li>
<li><b>Si /learn no encuentra resultados:</b> comprueba la conexión a internet (la primera vez descarga el catálogo), que exista el sidecar y que quede espacio en disco. Repite con un límite menor o ejecuta <code>/reindex</code>.
La búsqueda es local y no necesita conexión una vez descargados los libros.</li>
</ul>

<h2 style="color:#c6b7ff">6. Proyecto, archivos y modo herramientas</h2>
<ul>
<li><b>Elegir carpeta…:</b> fija la carpeta del proyecto (<code>/proyecto &lt;ruta&gt;</code>) y muestra su contenido.</li>
<li><b>Leer archivo…:</b> muestra un archivo de la carpeta del proyecto en el chat.</li>
<li><b>Crear archivo…:</b> pide ruta relativa y contenido, muestra una confirmación y nunca sobrescribe un archivo existente.</li>
<li><b>Indexar proyecto:</b> prepara los archivos del proyecto para recuperar fragmentos relacionados con tus preguntas. El índice se guarda en <code>$GENESYS_QT_HOME/index</code>.</li>
<li><b>Modo herramientas:</b> permite que el modelo proponga herramientas del agente. Las herramientas disponibles y sus permisos se ajustan en <b>Proyecto → Permisos del agente…</b>: lectura y búsqueda (<code>fs.list</code>, <code>fs.read</code>, <code>fs.glob</code>, <code>fs.grep</code>, <code>fs.tree</code>, <code>fs.outline</code>, <code>fs.file_info</code>), creación (<code>fs.create</code>), edición/sobrescritura (<code>fs.write</code>, <code>fs.edit</code>), borrado (<code>fs.delete</code>), shell/pruebas/builds (<code>shell.run</code>, <code>project.tests</code>, <code>run_build</code>), Git (<code>git.status/diff/log/branch/add/commit/push/pull</code>), red y descargas (<code>web.fetch</code>, <code>web.download</code>, <code>web.search</code>), MCP (<code>mcp.list/call/read_resource/get_prompt</code>), sistema (<code>host.*</code>), sandbox Python con bubblewrap (<code>sandbox.run</code>) y tareas persistentes (<code>todo.read/write</code>). Las operaciones sensibles piden confirmación; hay un límite de pasos y se rechazan repeticiones. Si cancelas una confirmación, no se ejecuta nada. Por defecto las capacidades peligrosas están desactivadas y se activan de forma explícita.</li>
<li><b>MCP:</b> en <b>Permisos del agente…</b> se configura un comando stdio o una URL HTTP de servidor MCP. El token opcional se lee de <code>GENESYS_MCP_TOKEN</code>. Las herramientas MCP se ejecutan bajo el permiso MCP y siempre piden confirmación.</li>
</ul>

<h2 style="color:#c6b7ff">7. Voz, dictado e imágenes</h2>
<ul>
<li><b>Leer respuestas en voz alta:</b> activa <b>Vista y voz → Leer respuestas en voz alta</b> o <code>/voz on</code>. Usa Speech Dispatcher (<code>spd-say</code>) en español.</li>
<li><b>Dictar:</b> pulsa <b>Dictar</b>, habla y pulsa <b>Terminar dictado</b> para añadir la transcripción al borrador. El dictado se procesa en el equipo.</li>
<li><b>Imagen:</b> añade una imagen PNG o JPEG para verla en el chat; el modelo de texto actual no recibe su contenido.</li>
<li>Si la voz no funciona, instala <code>speech-dispatcher</code> y comprueba que <code>spd-say</code> está en el PATH.</li>
</ul>

<h2 style="color:#c6b7ff">8. Menús y atajos de teclado</h2>
<table border="1" cellspacing="0" cellpadding="6" width="100%">
<tr style="background:#333a51"><th align="left">Menú</th><th align="left">Acciones principales</th></tr>
<tr><td><b>Conversación</b></td><td>Nueva, renombrar, importar del MVP, olvidar memoria, compartir memoria, MV2, aprender libros, buscar y reindexar Memvid.</td></tr>
<tr><td><b>Motor</b></td><td>Modelos, motor de inferencia (inference-engine/llama.cpp), dispositivo (CPU/OpenCL/automático), reintentar inicio, detener tarea.</td></tr>
<tr><td><b>Proyecto</b></td><td>Elegir carpeta, leer archivo, crear archivo, indexar proyecto, modo herramientas.</td></tr>
<tr><td><b>Vista y voz</b></td><td>Leer respuestas en voz alta, desplegar razonamiento.</td></tr>
<tr><td><b>Ayuda</b></td><td>Ayuda completa (F1) y Acerca de Genesys Desktop Agent.</td></tr>
</table>
<ul>
<li><b>F1:</b> abre esta ayuda. <b>Ctrl+N:</b> nueva conversación.</li>
<li><b>Intro:</b> envía el mensaje o ejecuta el comando. <b>Mayús+Intro:</b> nueva línea en el borrador.</li>
<li>Los elementos deshabilitados se activan cuando el motor está listo y no hay una tarea en curso.</li>
</ul>

<h2 style="color:#c6b7ff">9. Privacidad, datos locales y paquetes</h2>
<ul>
<li><b>Todo es local:</b> la inferencia, la memoria, los libros descargados, las conversaciones y los índices se guardan en tu equipo. Solo las descargas de modelos y libros usan internet.</li>
<li><b>Datos de la app:</b> <code>$GENESYS_QT_HOME</code> (o <code>~/.local/share/genesys-da/qt</code>): <code>conversations/</code>, <code>index/</code>, <code>memvid/</code> y <code>settings.ini</code>.</li>
<li><b>Modelos:</b> <code>GENESYS_MODEL_DIR</code> o <code>~/.local/share/genesys-da/models</code>. No se incluyen pesos en el paquete <code>.deb</code>.</li>
<li><b>Configuración del motor:</b> el modelo elegido en la app se pasa al motor como <code>GENESYS_CPP_MODEL</code>. La app también pasa <code>GENESYS_CPP_INDEX_DIR</code> y <code>GENESYS_CPP_KNOWLEDGE_DIR</code>.</li>
<li><b>Dependencias opcionales:</b> OpenCL necesita <code>intel-opencl-icd</code> o <code>mesa-opencl-icd</code>; la voz necesita <code>speech-dispatcher</code>; el paquete incluye los motores y el sidecar Memvid.</li>
</ul>

<h2 style="color:#c6b7ff">10. Solución de problemas</h2>
<ul>
<li><b>No cambia el modelo:</b> pulsa <b>Confirmar modelo</b> en <b>Motor → Modelos…</b>, comprueba que el GGUF se ve en la lista (elige su carpeta si está en otro sitio) y que no haya una tarea en curso.
Si el motor estaba cargando, la app lo detiene y lo reinicia con el modelo nuevo. Prueba también <code>/modelo &lt;id&gt;</code> y revisa la barra de estado.</li>
<li><b>El motor no arranca:</b> abre <b>Motor → Reintentar inicio</b>, comprueba que el archivo del modelo existe y es GGUF, que hay memoria/espacio suficiente y que el paquete Qt está instalado.
Puedes cambiar a CPU cuantizada si OpenCL falla.</li>
<li><b>No recupera conocimiento de los libros:</b> ejecuta <code>/memoria</code> para ver si hay entradas, <code>/buscar tu término</code> para comprobar el índice y <code>/reindex</code> si hace falta.
Pregunta usando palabras que aparezcan en el libro y asegúrate de que el motor está listo.</li>
<li><b>/learn falla:</b> revisa la conexión, el mensaje de error del chat y el espacio libre. Los recursos que ya existían se omiten sin duplicarse.</li>
<li><b>La voz o el dictado fallan:</b> instala <code>speech-dispatcher</code> y los paquetes de audio; prueba <code>spd-say "hola"</code> en una terminal.</li>
<li><b>Errores de configuración antigua:</b> si el motor informa de config.json o de una ruta inexistente, pulsa <b>Confirmar modelo</b> con un GGUF válido para guardar una configuración nueva en la app Qt.</li>
</ul>

<h2 style="color:#c6b7ff">11. Versión y soporte</h2>
<p><b>Genesys Desktop Agent %1</b> · Aplicación Qt con motor de inferencia local y memoria Memvid.</p>
<p>Para consultar la versión abre <b>Ayuda → Acerca de Genesys Desktop Agent</b>. Para repetir esta ayuda pulsa <b>F1</b> o escribe <code>/ayuda</code>.</p>
</body></html>
)HELP").arg(GENESYS_VERSION);
    }

    void showHelp() {
        auto *dialog = new QDialog(this);
        dialog->setObjectName("help-dialog");
        dialog->setAttribute(Qt::WA_DeleteOnClose);
        dialog->setWindowTitle("Ayuda de Genesys Desktop Agent");
        dialog->resize(900, 760);
        auto *layout = new QVBoxLayout(dialog);
        auto *browser = new QTextBrowser(dialog);
        browser->setObjectName("help-browser");
        browser->setOpenExternalLinks(true);
        browser->setHtml(helpHtml());
        layout->addWidget(browser, 1);
        auto *buttons = new QDialogButtonBox(QDialogButtonBox::Close, dialog);
        connect(buttons, &QDialogButtonBox::rejected, dialog, &QDialog::reject);
        connect(buttons, &QDialogButtonBox::accepted, dialog, &QDialog::accept);
        layout->addWidget(buttons);
        dialog->open();
    }

    void showInfo(const QString &title, const QString &body) {
        auto *dialog = new QMessageBox(QMessageBox::Information, title, body, QMessageBox::Close, this);
        dialog->setAttribute(Qt::WA_DeleteOnClose);
        dialog->setTextFormat(Qt::RichText);
        dialog->setIconPixmap(QIcon(":/genesys-da/app").pixmap(84, 84));
        dialog->open();
    }

    void loadAgentPermissions(const QSettings &saved) {
        agentPermissions_ = AgentTools::Permissions{};
        agentPermissions_.files = saved.value("agent/files", true).toBool();
        agentPermissions_.create = saved.value("agent/create", true).toBool();
        agentPermissions_.edit = saved.value("agent/edit", false).toBool();
        agentPermissions_.remove = saved.value("agent/delete", false).toBool();
        agentPermissions_.shell = saved.value("agent/shell", false).toBool();
        agentPermissions_.git = saved.value("agent/git", false).toBool();
        agentPermissions_.network = saved.value("agent/network", false).toBool();
        agentPermissions_.mcp = saved.value("agent/mcp", false).toBool();
        agentPermissions_.host = saved.value("agent/host", false).toBool();
        agentPermissions_.sandbox = saved.value("agent/sandbox", false).toBool();
        agentPermissions_.todo = saved.value("agent/todo", true).toBool();
        mcpServer_ = qEnvironmentVariable("GENESYS_MCP_SERVER").trimmed().isEmpty()
                         ? saved.value("agent/mcp_server").toString()
                         : qEnvironmentVariable("GENESYS_MCP_SERVER").trimmed();
    }

    void saveAgentPermissions() {
        QSettings saved(previewDirectory() + "/settings.ini", QSettings::IniFormat);
        saved.setValue("agent/files", agentPermissions_.files);
        saved.setValue("agent/create", agentPermissions_.create);
        saved.setValue("agent/edit", agentPermissions_.edit);
        saved.setValue("agent/delete", agentPermissions_.remove);
        saved.setValue("agent/shell", agentPermissions_.shell);
        saved.setValue("agent/git", agentPermissions_.git);
        saved.setValue("agent/network", agentPermissions_.network);
        saved.setValue("agent/mcp", agentPermissions_.mcp);
        saved.setValue("agent/mcp_server", mcpServer_);
        saved.setValue("agent/host", agentPermissions_.host);
        saved.setValue("agent/sandbox", agentPermissions_.sandbox);
        saved.setValue("agent/todo", agentPermissions_.todo);
        saved.sync();
    }

    QString mcpServerValue() const {
        const auto env = qEnvironmentVariable("GENESYS_MCP_SERVER").trimmed();
        return env.isEmpty() ? mcpServer_ : env;
    }

    QString mcpTokenValue() const {
        return qEnvironmentVariable("GENESYS_MCP_TOKEN").trimmed();
    }

    AgentTools::Context agentContext() const {
        AgentTools::Context context;
        context.workspace = projectRoot_;
        context.stateDirectory = previewDirectory() + "/agent";
        context.mcpServer = mcpServerValue();
        context.mcpToken = mcpTokenValue();
        context.mcpTimeoutSeconds = 30;
        context.permissions = agentPermissions_;
        return context;
    }

    void showAgentPermissions() {
        QDialog dialog(this);
        dialog.setWindowTitle("Permisos del agente");
        dialog.setObjectName("agent-permissions-dialog");
        auto *layout = new QVBoxLayout(&dialog);
        auto *intro = new QLabel("Marca las capacidades que el modo herramientas puede usar. "
                                 "Las operaciones sensibles seguirán pidiendo confirmación.", &dialog);
        intro->setWordWrap(true);
        layout->addWidget(intro);
        auto *form = new QFormLayout;
        auto addCheck = [&](const QString &label, bool checked) {
            auto *box = new QCheckBox(label, &dialog);
            box->setChecked(checked);
            form->addRow(box);
            return box;
        };
        auto *files = addCheck("Lectura y búsqueda en el proyecto", agentPermissions_.files);
        auto *create = addCheck("Crear archivos nuevos", agentPermissions_.create);
        auto *edit = addCheck("Editar o sobrescribir archivos existentes", agentPermissions_.edit);
        auto *remove = addCheck("Eliminar archivos", agentPermissions_.remove);
        auto *shell = addCheck("Ejecutar shell, pruebas y builds", agentPermissions_.shell);
        auto *git = addCheck("Usar Git (estado, diff, add, commit, push, pull)", agentPermissions_.git);
        auto *network = addCheck("Acceder a red, buscar y descargar URLs", agentPermissions_.network);
        auto *mcp = addCheck("Usar servidor MCP configurado", agentPermissions_.mcp);
        auto *host = addCheck("Consultar sensores del sistema (CPU, memoria, disco, red, fecha)", agentPermissions_.host);
        auto *sandbox = addCheck("Ejecutar Python en sandbox (bubblewrap, sin red)", agentPermissions_.sandbox);
        auto *todo = addCheck("Usar lista de tareas persistente", agentPermissions_.todo);
        auto *server = new QLineEdit(mcpServerValue(), &dialog);
        server->setObjectName("mcp-server");
        server->setPlaceholderText("python3 servidor_mcp.py o http://127.0.0.1:8077/mcp");
        form->addRow("Servidor MCP (opcional):", server);
        layout->addLayout(form);
        auto *note = new QLabel("El token MCP opcional se lee de la variable GENESYS_MCP_TOKEN.", &dialog);
        note->setWordWrap(true);
        layout->addWidget(note);
        auto *buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, &dialog);
        connect(buttons, &QDialogButtonBox::accepted, &dialog, &QDialog::accept);
        connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
        layout->addWidget(buttons);
        if (dialog.exec() != QDialog::Accepted) return;
        agentPermissions_.files = files->isChecked();
        agentPermissions_.create = create->isChecked();
        agentPermissions_.edit = edit->isChecked();
        agentPermissions_.remove = remove->isChecked();
        agentPermissions_.shell = shell->isChecked();
        agentPermissions_.git = git->isChecked();
        agentPermissions_.network = network->isChecked();
        agentPermissions_.mcp = mcp->isChecked();
        agentPermissions_.host = host->isChecked();
        agentPermissions_.sandbox = sandbox->isChecked();
        agentPermissions_.todo = todo->isChecked();
        if (qEnvironmentVariable("GENESYS_MCP_SERVER").trimmed().isEmpty())
            mcpServer_ = server->text().trimmed();
        saveAgentPermissions();
        status_->setText("Permisos del agente actualizados.");
    }

    bool ensureProject() {
        if (!store_ || backend_.busy()) return false;
        if (!projectRoot_.isEmpty()) return true;
        projectRoot_ = QFileDialog::getExistingDirectory(this, "Selecciona una carpeta de proyecto");
        return !projectRoot_.isEmpty();
    }
    static QString engineExecutable(const QString &name) {
        QString executable;
        if (name == "inference-engine") executable = "genesys-da-inference-engine";
        else if (name == "llama.cpp") executable = "genesys-da-engine-cpp";
        else return {};
        const auto base = QCoreApplication::applicationDirPath();
        for (const auto &candidate : {base + "/engine/" + executable, base + "/" + executable})
            if (QFileInfo(candidate).isExecutable()) return candidate;
        return QStandardPaths::findExecutable(executable);
    }
    QString backendPath() const {
        const auto configured = qEnvironmentVariable("GENESYS_BACKEND");
        if (!configured.isEmpty()) return configured;
        const auto executable = engineExecutable(engineName_);
        if (!executable.isEmpty()) return executable;
        return engineName_ == "llama.cpp" ? QStringLiteral("genesys-da-engine-cpp")
                                          : QStringLiteral("genesys-da-inference-engine");
    }
    void updateEngineMenu() {
        for (auto *action : engineMenu_->actions())
            action->setChecked(action->data().toString() == engineName_);
        engineMenu_->setEnabled(!engineMenu_->actions().isEmpty() &&
                                qEnvironmentVariableIsEmpty("GENESYS_BACKEND") &&
                                !agentActive_ && backend_.canChooseModel());
        updateDeviceMenu();
    }
    void updateDeviceMenu() {
        if (!deviceMenu_) return;
        for (auto *action : deviceMenu_->actions())
            action->setChecked(action->data().toString() == backend_.preferredBackend());
        deviceMenu_->setEnabled(engineName_ == "inference-engine" &&
                                qEnvironmentVariableIsEmpty("GENESYS_BACKEND") &&
                                !agentActive_ && backend_.canChooseModel());
    }
    static QString modelDownloaderPath() {
        const auto configured = qEnvironmentVariable("GENESYS_MODEL_DOWNLOADER");
        if (!configured.isEmpty()) return configured;
        const auto base = QCoreApplication::applicationDirPath();
        for (const auto &candidate : {base + "/engine/genesys-da-model-download", base + "/genesys-da-model-download"})
            if (QFileInfo(candidate).isExecutable()) return candidate;
        return QStringLiteral("genesys-da-model-download");
    }
    static QString defaultModelDirectory() {
        auto base = qEnvironmentVariable("GENESYS_HOME");
        if (base.isEmpty()) base = QDir::homePath() + "/.local/share/genesys-da";
        auto directory = qEnvironmentVariable("GENESYS_MODEL_DIR");
        if (directory.isEmpty()) directory = QDir(base).filePath("models");
        return directory;
    }

    // First run: if no model was chosen, fetch the recommended compact model
    // once so the application is usable right after installing the package.
    bool prepareFirstModel(QSettings &saved, const QString &environmentModel,
                           const QString &savedModel) {
        if (!environmentModel.isEmpty()) return false;
        if (!savedModel.isEmpty() && QFileInfo::exists(savedModel)) return false;
        if (qEnvironmentVariable("GENESYS_AUTO_MODEL") == "0") return false;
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
        auto dir = qEnvironmentVariable("GENESYS_QT_HOME");
        if (!dir.isEmpty()) {
            QDir().mkpath(dir);
            QFile::setPermissions(dir, QFileDevice::ReadOwner |
                                          QFileDevice::WriteOwner |
                                          QFileDevice::ExeOwner);
            return dir;
        }
        static QString cached;
        if (cached.isEmpty()) {
            const auto base = QDir::homePath() + "/.local/share/genesys-da/qt";
            const auto old = QDir::homePath() + "/.local/share/genesys-da-qt-preview";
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
        auto base = qEnvironmentVariable("GENESYS_HOME");
        if (base.isEmpty()) base = QDir::homePath() + "/.local/share/genesys-da";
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
#ifdef GENESYS_UI_MV2
    static QString memvidExecutable() {
        const auto configured = qEnvironmentVariable("GENESYS_MEMVID_BIN");
        if (!configured.isEmpty() && QFileInfo(configured).isExecutable()) return configured;
        const auto base = QCoreApplication::applicationDirPath();
        for (const auto &candidate : {base + "/engine/genesys-da-memvid", base + "/genesys-da-memvid"})
            if (QFileInfo(candidate).isExecutable()) return candidate;
        return QStandardPaths::findExecutable("genesys-da-memvid");
    }

    static QString memvidDirectory() { return previewDirectory() + "/memvid"; }

    bool runMemvid(const QStringList &arguments, QByteArray *output, QString *error) {
        const auto executable = memvidExecutable();
        if (executable.isEmpty()) {
            if (error) *error = "No se encontró el ejecutable genesys-da-memvid.";
            return false;
        }
        QProcess process;
        process.setProcessChannelMode(QProcess::SeparateChannels);
        process.start(executable, arguments);
        if (!process.waitForStarted(10000)) {
            if (error) *error = "No se pudo iniciar la memoria Memvid: " + process.errorString();
            return false;
        }
        QProgressDialog progress("Procesando memoria Memvid…", "Cancelar", 0, 0, this);
        progress.setWindowTitle("Memoria Memvid");
        progress.setWindowModality(Qt::ApplicationModal);
        progress.setMinimumDuration(400);
        progress.setAutoClose(false);
        progress.setAutoReset(false);
        while (process.state() != QProcess::NotRunning) {
            QCoreApplication::processEvents(QEventLoop::AllEvents, 100);
            process.waitForFinished(100);
            if (progress.wasCanceled()) {
                process.kill();
                process.waitForFinished(1000);
                if (error) *error = "Operación de memoria Memvid cancelada.";
                return false;
            }
        }
        progress.close();
        const auto standardOutput = process.readAllStandardOutput();
        const auto standardError = process.readAllStandardError();
        if (output) *output = standardOutput;
        if (process.exitStatus() != QProcess::NormalExit || process.exitCode() != 0) {
            const auto detail = QString::fromUtf8(standardError).trimmed().isEmpty()
                ? QString::fromUtf8(standardOutput).trimmed()
                : QString::fromUtf8(standardError).trimmed();
            if (error) *error = detail.isEmpty() ? "La memoria Memvid terminó con error." : detail;
            return false;
        }
        return true;
    }

    void learnBooks() {
        if (!store_ || backend_.busy() || agentActive_) return;
        bool accepted = false;
        const auto language = QInputDialog::getItem(this, "Aprender libros", "Lenguaje:",
            QStringList{"Python", "C", "C++"}, 0, false, &accepted);
        if (!accepted) return;
        const int limit = QInputDialog::getInt(this, "Aprender libros",
            "Máximo de recursos a descargar:", 3, 1, 20, 1, &accepted);
        if (!accepted) return;
        QByteArray output;
        QString error;
        status_->setText("Descargando libros de " + language + " a memoria Memvid…");
        if (!runMemvid({"download-books", "--language", language.toLower(),
                        "--limit", QString::number(limit), "--memory-dir", memvidDirectory()},
                       &output, &error)) {
            status_->setText("No se pudo aprender libros en Memvid.");
            QMessageBox::warning(this, "Aprender libros", error);
            return;
        }
        const auto summary = QJsonDocument::fromJson(output.trimmed()).object();
        const auto message = QString("%1 recursos de %2; %3 fragmentos indexados en MV2 (%4 ya presentes).")
            .arg(summary.value("resources_ingested").toInt())
            .arg(summary.value("language_name").toString(language))
            .arg(summary.value("chunks_indexed").toInt())
            .arg(summary.value("chunks_skipped").toInt());
        status_->setText(message);
        QMessageBox::information(this, "Memoria Memvid", message);
    }

    void searchMemvid() {
        if (backend_.busy() || agentActive_) return;
        bool accepted = false;
        const auto query = QInputDialog::getText(this, "Buscar en memoria Memvid",
            "Palabras clave o pregunta:", QLineEdit::Normal, QString(), &accepted);
        if (!accepted || query.trimmed().isEmpty()) return;
        QByteArray output;
        QString error;
        status_->setText("Buscando en memoria Memvid…");
        if (!runMemvid({"search", "--query", query.trimmed(), "--limit", "8",
                        "--memory-dir", memvidDirectory()}, &output, &error)) {
            status_->setText("No se pudo consultar la memoria Memvid.");
            QMessageBox::warning(this, "Memoria Memvid", error);
            return;
        }
        const auto matches = QJsonDocument::fromJson(output.trimmed()).array();
        if (matches.isEmpty()) {
            status_->setText("Sin resultados en memoria Memvid.");
            QMessageBox::information(this, "Memoria Memvid",
                "No hay fragmentos que coincidan con la búsqueda.");
            return;
        }
        QStringList lines;
        for (const auto &value : matches) {
            const auto match = value.toObject();
            lines.append(match.value("source").toString() + "\n" + match.value("content").toString().simplified());
        }
        status_->setText(QString("%1 fragmentos encontrados en memoria Memvid.").arg(matches.size()));
        QMessageBox::information(this, "Memoria Memvid", lines.join("\n\n"));
    }

    void reindexMemvid() {
        if (backend_.busy() || agentActive_) return;
        QByteArray output;
        QString error;
        status_->setText("Reindexando memoria Memvid…");
        if (!runMemvid({"rebuild", "--memory-dir", memvidDirectory()}, &output, &error)) {
            status_->setText("No se pudo reindexar la memoria Memvid.");
            QMessageBox::warning(this, "Memoria Memvid", error);
            return;
        }
        const auto summary = QJsonDocument::fromJson(output.trimmed()).object();
        const auto message = QString("Memoria Memvid reindexada: %1 entradas.")
            .arg(summary.value("entries").toInt());
        status_->setText(message);
        QMessageBox::information(this, "Memoria Memvid", message);
    }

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
        constexpr int kSemanticLimit = 64;
        if (conversations.size() > kSemanticLimit) {
            QMessageBox::information(this, "Buscar en MV2",
                                     QString("Esta memoria contiene %1 conversaciones. "
                                             "La búsqueda semántica local procesa hasta %2 por "
                                             "consulta; se usará la búsqueda léxica sobre todas.")
                                         .arg(conversations.size())
                                         .arg(kSemanticLimit));
            showMv2Matches(conversations, searchMv2Conversations(conversations, query, 8));
            return;
        }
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
                                                       QDir::home().filePath("genesys-da-memory"));
        if (path.isEmpty()) return;
        const auto frame = [time = now.toSecsSinceEpoch()](const QJsonObject &payload, const QJsonArray &tags) {
            const auto bytes = QJsonDocument(payload).toJson(QJsonDocument::Compact);
            return QJsonObject{{"timestamp", time}, {"etiquetas", tags},
                               {"contenido_base64", QString::fromLatin1(bytes.toBase64())}};
        };
        const auto core = frame({{"agent", "Genesys Desktop Agent"}, {"version", "1.0.0"}, {"created_at", timestamp}},
                                {"type=core", "section=identity"});
        QJsonObject conversation{{"id", active.value("id")},
                                 {"title", active.value("title").toString()},
                                 {"timestamp", timestamp},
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
        responseAvatar_ = replyAvatarAsset(text);
        auto blocks = MessageContent::fromText(reply.answer);
        if (!reply.thinking.isEmpty())
            blocks.prepend(QJsonObject{{"type", "thinking"}, {"text", reply.thinking}});
        if (appendBlocks("assistant", reply.answer, blocks) && speechAction_->isChecked() &&
            !reply.answer.trimmed().isEmpty() && speech_.state() == QProcess::NotRunning) {
            speech_.start("spd-say", {"-l", "es", "--", reply.answer.left(4000)});
        }
        updateAvatar();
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
                "<img src=':/genesys-da/welcome' width='%1' alt='Genesys Desktop Agent en espera'>"
                "<p style='color:#b4bdd5;margin-top:18px'>Hola, soy Genesys Desktop Agent. ¿En qué puedo ayudarte?</p>"
                "<p style='color:#8792ad;font-size:12px'>Intro para enviar · Mayús+Intro para una línea nueva · /ayuda para comandos</p>"
                "</div>").arg(qMin(450, width() - 112));
        }
        for (const auto &value : messages) {
            const auto item = value.toObject();
            const auto role = item.value("role").toString();
            const auto name = role == "user" ? "Tú" : role == "error" ? "Aviso" : role == "tool" ? "Herramienta" : "Genesys Desktop Agent";
            const auto color = role == "user" ? "#ffab80" : role == "error" ? "#ff8b8b" : "#d8c8ff";
            const auto blocks = item.value("blocks").isArray() ? item.value("blocks").toArray() : MessageContent::fromText(item.value("text").toString());
            const auto stamp = QDateTime::fromString(item.value("timestamp").toString(), Qt::ISODate);
            const auto time = stamp.isValid() ? stamp.toLocalTime().toString("HH:mm") : QString();
            const auto label = QString("<b style='color:%1'>%2</b>%3").arg(color, name,
                time.isEmpty() ? QString() : QString("<span style='color:#8792ad;font-size:11px'> · %1</span>").arg(time));
            QString reasoning;
            QJsonArray visible;
            for (const auto &value : blocks) {
                const auto block = value.toObject();
                const auto type = block.value("type").toString();
                if (type == "thinking") {
                    const auto id = item.value("id").toString();
                    const bool open = expandThinking_ != thinkingOverrides_.contains(id);
                    reasoning += QString("<p><a style='color:#c6b7ff' href='genesys-da-thinking:%1'>%2 razonamiento</a></p>")
                                .arg(id.toHtmlEscaped(), open ? "▾ Ocultar" : "▸ Mostrar");
                    if (open) reasoning += "<p style='color:#b4bdd5'>" +
                        block.value("text").toString().toHtmlEscaped().replace('\n', "<br>") + "</p>";
                    continue;
                }
                visible.append(value);
                if (type != "image") continue;
                const auto encoded = block.value("data").toString().toLatin1();
                if (encoded.size() > 7 * 1024 * 1024) continue;
                const auto image = decodeImage(QByteArray::fromBase64(encoded));
                if (!image.isNull()) history_->document()->addResource(QTextDocument::ImageResource,
                    QUrl("genesys-da-image:" + block.value("id").toString()), image);
            }
            const auto body = MessageContent::asHtml(visible);
            if (role == "assistant") {
                const auto original = item.value("text").toString();
                html += QString("<table cellspacing='0' cellpadding='0' style='margin-top:16px'><tr>"
                                "<td valign='top'><img src=':/genesys-da/%1' width='60' height='60' alt='%2'></td>"
                                "<td style='padding-left:10px'>%3%4</td></tr></table>")
                            .arg(replyAvatarAsset(original), replyAvatarDescription(original), label, reasoning + body);
            } else {
                html += QString("<p style='margin-top:16px'>%1</p>%2").arg(label, body);
            }
        }
        history_->setHtml(html + "</div></body></html>");
        if (draftTimer_.isActive()) {
            draftStart_ = history_->document()->characterCount() - 1;
            refreshDraft();
        }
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
    static QString currentConfiguredModel() {
        const auto environment = qEnvironmentVariable("GENESYS_CPP_MODEL");
        if (!environment.isEmpty()) return environment;
        QSettings saved(ChatWindow::previewDirectory() + "/settings.ini", QSettings::IniFormat);
        return saved.value("engine/model").toString();
    }

    static bool parseToggle(const QString &args, bool current, bool *ok) {
        *ok = true;
        const auto value = args.trimmed().toLower();
        if (value.isEmpty()) return !current;
        if (value == "on" || value == "true" || value == "1" || value == "si" ||
            value == "sí" || value == "activar" || value == "enable" || value == "yes")
            return true;
        if (value == "off" || value == "false" || value == "0" || value == "no" ||
            value == "desactivar" || value == "disable")
            return false;
        *ok = false;
        return current;
    }

    void commandResult(const QString &text, bool error = false) {
        append(error ? "error" : "tool", text);
    }

    QString robotActivityText() const {
        switch (backend_.activity()) {
        case Backend::Activity::Offline: return "sin conexión con el motor";
        case Backend::Activity::Loading: return "cargando";
        case Backend::Activity::Ready: return "listo";
        case Backend::Activity::Generating: return "generando";
        case Backend::Activity::Indexing: return "indexando";
        }
        return "desconocido";
    }

    bool handleSlashCommand(const QString &raw) {
        const auto trimmed = raw.trimmed();
        if (!trimmed.startsWith('/')) return false;
        if (!store_) return true;
        if (!append("user", trimmed)) return true;
        const auto withoutSlash = trimmed.mid(1);
        static const QRegularExpression whitespace("\\s+");
        const auto firstSpace = withoutSlash.indexOf(whitespace);
        const auto name = (firstSpace < 0 ? withoutSlash : withoutSlash.left(firstSpace)).toLower();
        const auto args = firstSpace < 0 ? QString() : withoutSlash.mid(firstSpace + 1).trimmed();
        auto fail = [this](const QString &text) { commandResult(text, true); };
        auto result = [this](const QString &text) { commandResult(text); };
        auto showMemoryStatus = [this]() {
#ifdef GENESYS_UI_MV2
            QStringList lines{"Estado de la memoria Memvid:"};
            lines.append("Carpeta: " + memvidDirectory());
            QByteArray output;
            QString error;
            if (runMemvid({"status", "--memory-dir", memvidDirectory()}, &output, &error)) {
                const auto body = QJsonDocument::fromJson(output.trimmed()).object();
                lines.append(QString("Entradas en el índice: %1").arg(body.value("entries").toInt()));
                lines.append(QString("Segmentos MV2 de conocimiento: %1").arg(body.value("knowledge_segments").toInt()));
            } else {
                lines.append("No se pudo leer el estado de Memvid: " + error);
            }
            lines.append("Motor: " + engineName_ + " · " + robotActivityText());
            if (!backend_.readyStatus().isEmpty()) lines.append("Estado del motor: " + backend_.readyStatus());
            lines.append("Usa /learn <lenguaje>, /buscar <consulta> y /reindex para gestionar la memoria.");
            commandResult(lines.join("\n"));
#else
            commandResult("La integración Memvid no está disponible en esta compilación.", true);
#endif
        };

        if (name == "ayuda" || name == "help" || name == "comandos" || name == "?") {
            showHelp();
            result("Ayuda completa abierta. Comandos principales: /learn <lenguaje>, /buscar <consulta>, /reindex, /modelos, /modelo <id|ruta>, /memoria y /config.");
            return true;
        }

        if (name == "learn" || name == "download-books" || name == "aprender") {
#ifdef GENESYS_UI_MV2
            if (backend_.busy() || agentActive_) {
                fail("Espera a que termine la tarea actual antes de aprender libros en Memvid.");
                return true;
            }
            const auto parts = args.split(whitespace, Qt::SkipEmptyParts);
            if (parts.isEmpty()) {
                fail("Uso: /learn <lenguaje> [límite]. Ejemplos: /learn python, /learn C 3, /learn cpp 2. El límite es 1–20 (por defecto 3).");
                return true;
            }
            int limit = 3;
            if (parts.size() > 1) {
                bool valid = false;
                limit = parts[1].toInt(&valid);
                if (!valid || limit < 1 || limit > 20) {
                    fail("El límite debe ser un número entre 1 y 20. Ejemplo: /learn python 3.");
                    return true;
                }
            }
            const auto language = parts[0];
            status_->setText("Descargando libros de " + language + " a memoria Memvid…");
            QByteArray output;
            QString error;
            if (!runMemvid({"download-books", "--language", language,
                            "--limit", QString::number(limit),
                            "--memory-dir", memvidDirectory()}, &output, &error)) {
                status_->setText("No se pudo aprender libros en Memvid.");
                fail("No se pudo aprender libros en Memvid: " + error);
                return true;
            }
            const auto summary = QJsonDocument::fromJson(output.trimmed()).object();
            if (summary.isEmpty()) {
                fail("La memoria Memvid devolvió una respuesta vacía o no válida.");
                return true;
            }
            const auto message = QString("Memvid aprendió de %1: %2 recursos descargados, %3 fragmentos indexados en MV2 (%4 ya presentes). El conocimiento ya está disponible para tus preguntas.")
                .arg(summary.value("language_name").toString(language))
                .arg(summary.value("resources_ingested").toInt())
                .arg(summary.value("chunks_indexed").toInt())
                .arg(summary.value("chunks_skipped").toInt());
            status_->setText(message);
            result(message);
#else
            fail("La integración Memvid no está disponible en esta compilación.");
#endif
            return true;
        }

        if (name == "lenguajes" || name == "languages" || name == "books" || name == "libros") {
#ifdef GENESYS_UI_MV2
            if (backend_.busy() || agentActive_) {
                fail("Espera a que termine la tarea actual para consultar el catálogo de libros.");
                return true;
            }
            QByteArray output;
            QString error;
            status_->setText("Consultando el catálogo de lenguajes…");
            if (!runMemvid({"languages", "--memory-dir", memvidDirectory()}, &output, &error)) {
                status_->setText("No se pudo consultar el catálogo de libros.");
                fail("No se pudo consultar el catálogo de libros: " + error);
                return true;
            }
            const auto body = QJsonDocument::fromJson(output.trimmed()).object();
            const auto languages = body.value("languages").toArray();
            if (languages.isEmpty()) {
                fail("El catálogo de lenguajes está vacío. Comprueba la conexión a internet.");
                return true;
            }
            QStringList lines{"Lenguajes disponibles para /learn (catálogo de libros gratuitos):"};
            int shown = 0;
            for (const auto &value : languages) {
                if (shown++ >= 80) break;
                const auto entry = value.toObject();
                lines.append("• " + entry.value("key").toString() + " — " + entry.value("name").toString() +
                             QString(" (%1 recursos)").arg(entry.value("resources").toInt()));
            }
            if (languages.size() > shown)
                lines.append(QString("… y %1 lenguajes más.").arg(languages.size() - shown));
            lines.append("Usa /learn <lenguaje> [límite] para descargar libros, por ejemplo /learn python o /learn C 3.");
            status_->setText(QString("%1 lenguajes disponibles.").arg(languages.size()));
            result(lines.join("\n"));
#else
            fail("La integración Memvid no está disponible en esta compilación.");
#endif
            return true;
        }

        if (name == "buscar" || name == "search" || name == "memvid") {
#ifdef GENESYS_UI_MV2
            if (name == "memvid" && args.isEmpty()) {
                showMemoryStatus();
                return true;
            }
            if (args.isEmpty()) {
                fail("Uso: /buscar <consulta>. Ejemplo: /buscar diccionarios en Python.");
                return true;
            }
            if (backend_.busy() || agentActive_) {
                fail("Espera a que termine la tarea actual antes de buscar en Memvid.");
                return true;
            }
            {
                QByteArray output;
                QString error;
                status_->setText("Buscando en memoria Memvid…");
                if (!runMemvid({"search", "--query", args, "--limit", "8",
                                "--memory-dir", memvidDirectory()}, &output, &error)) {
                    status_->setText("No se pudo consultar la memoria Memvid.");
                    fail("No se pudo consultar la memoria Memvid: " + error);
                    return true;
                }
                const auto matches = QJsonDocument::fromJson(output.trimmed()).array();
                if (matches.isEmpty()) {
                    status_->setText("Sin resultados en memoria Memvid.");
                    result("Sin resultados en memoria Memvid para «" + args + "». Prueba /learn <lenguaje> o /reindex.");
                    return true;
                }
                QStringList lines{"Resultados en memoria Memvid para «" + args + QString("»:")};
                int index = 1;
                for (const auto &value : matches) {
                    const auto match = value.toObject();
                    lines.append(QString("%1. %2\n%3").arg(index++)
                                     .arg(match.value("source").toString())
                                     .arg(match.value("content").toString().simplified()));
                }
                status_->setText(QString("%1 fragmentos encontrados en memoria Memvid.").arg(matches.size()));
                result(lines.join("\n\n"));
            }
#else
            fail("La integración Memvid no está disponible en esta compilación.");
#endif
            return true;
        }

        if (name == "reindex" || name == "reindexar") {
#ifdef GENESYS_UI_MV2
            if (backend_.busy() || agentActive_) {
                fail("Espera a que termine la tarea actual antes de reindexar Memvid.");
                return true;
            }
            QByteArray output;
            QString error;
            status_->setText("Reindexando memoria Memvid…");
            if (!runMemvid({"rebuild", "--memory-dir", memvidDirectory()}, &output, &error)) {
                status_->setText("No se pudo reindexar la memoria Memvid.");
                fail("No se pudo reindexar la memoria Memvid: " + error);
                return true;
            }
            const auto summary = QJsonDocument::fromJson(output.trimmed()).object();
            const auto message = QString("Memoria Memvid reindexada: %1 entradas.").arg(summary.value("entries").toInt());
            status_->setText(message);
            result(message);
#else
            fail("La integración Memvid no está disponible en esta compilación.");
#endif
            return true;
        }

        if (name == "memoria" || name == "stats") {
            showMemoryStatus();
            return true;
        }

        if (name == "modelos" || name == "models") {
            const auto current = currentConfiguredModel();
            const auto currentCanonical = current.isEmpty() ? QString()
                : (QFileInfo(current).exists() ? QFileInfo(current).canonicalFilePath()
                                               : QFileInfo(current).absoluteFilePath());
            QStringList lines;
            lines.append("Modelo en uso: " + (current.isEmpty() ? QString("(ninguno)")
                                                               : QFileInfo(current).fileName() + " — " + current));
            lines.append("Motor: " + engineName_ + " · dispositivo preferido: " + backend_.preferredBackend());
            const auto directory = defaultModelDirectory();
            const auto files = QDir(directory).entryInfoList({"*.gguf"}, QDir::Files, QDir::Name);
            if (files.isEmpty()) {
                lines.append("No hay modelos GGUF en " + directory + ". Usa /modelo abrir o Motor → Modelos… para descargar uno.");
            } else {
                lines.append("Modelos instalados en " + directory + ":");
                for (const auto &info : files) {
                    const bool active = !currentCanonical.isEmpty() &&
                        info.canonicalFilePath() == currentCanonical;
                    const auto sizeMb = qMax<qint64>(1, info.size() / (1024 * 1024));
                    lines.append(QString("%1 %2 (%3 MiB)").arg(active ? "●" : "○")
                                     .arg(info.completeBaseName()).arg(sizeMb));
                }
            }
            lines.append("Cambia con /modelo <id|ruta> o pulsa Motor → Modelos…");
            result(lines.join("\n"));
            return true;
        }

        if (name == "modelo" || name == "model") {
            const auto argument = args.trimmed();
            const auto current = currentConfiguredModel();
            if (argument.isEmpty() || argument.compare("actual", Qt::CaseInsensitive) == 0 ||
                argument.compare("current", Qt::CaseInsensitive) == 0) {
                result("Modelo activo: " + (current.isEmpty() ? QString("(ninguno)") : current) +
                       "\nMotor: " + engineName_ + " · dispositivo: " + backend_.preferredBackend() +
                       "\nUsa /modelos para listar modelos o /modelo <id|ruta> para cambiar.");
                return true;
            }
            if (argument.compare("abrir", Qt::CaseInsensitive) == 0 ||
                argument.compare("open", Qt::CaseInsensitive) == 0) {
                result("Abriendo el diálogo de modelos…");
                QTimer::singleShot(0, modelsButton_, &QAction::trigger);
                return true;
            }
            if (!backend_.canChooseModel() || agentActive_) {
                fail("El motor está ocupado. Detén la tarea o espera a que termine para cambiar de modelo.");
                return true;
            }
            QString path;
            const QFileInfo direct(argument);
            if (direct.isFile()) {
                path = direct.absoluteFilePath();
            } else {
                auto filename = argument;
                if (!filename.endsWith(".gguf", Qt::CaseInsensitive)) filename += ".gguf";
                path = QFileInfo(QDir(defaultModelDirectory()).filePath(filename)).absoluteFilePath();
            }
            if (!QFileInfo(path).isFile()) {
                fail("No se encontró el modelo «" + argument + "». Usa /modelos para ver los disponibles o /modelo abrir.");
                return true;
            }
            QFile modelFile(path);
            if (!modelFile.open(QIODevice::ReadOnly) || modelFile.read(4) != "GGUF") {
                fail("El archivo no es un modelo GGUF válido: " + path);
                return true;
            }
            if (!applyModelSelection(path)) {
                fail("No se pudo cambiar al modelo " + QFileInfo(path).fileName() + ". Espera a que termine la tarea actual y vuelve a intentarlo.");
                return true;
            }
            result("Cambiando al modelo " + QFileInfo(path).completeBaseName() + ". El motor se reiniciará y conservará el dispositivo seleccionado.");
            return true;
        }

        if (name == "nueva" || name == "new" || name == "nuevo") {
            if (!store_ || backend_.busy() || agentActive_) {
                fail("Espera a que termine la tarea actual para crear otra conversación.");
                return true;
            }
            newConversation_->trigger();
            result("Nueva conversación creada.");
            return true;
        }

        if (name == "limpiar" || name == "clear") {
            if (!store_ || backend_.busy() || agentActive_) {
                fail("Espera a que termine la tarea actual para limpiar la conversación.");
                return true;
            }
            QString error;
            if (!store_->clearActive(&error)) {
                fail("No se pudo limpiar la conversación: " + error);
                return true;
            }
            refreshConversations();
            render();
            result("Conversación limpiada. La memoria recordada se conserva; usa /olvidar para borrarla.");
            return true;
        }

        if (name == "renombrar" || name == "rename" || name == "title") {
            if (args.isEmpty()) {
                fail("Uso: /renombrar <nuevo título>.");
                return true;
            }
            if (!store_ || backend_.busy() || agentActive_) {
                fail("Espera a que termine la tarea actual para renombrar la conversación.");
                return true;
            }
            QString error;
            if (!store_->setTitle(args, &error)) {
                fail("No se pudo renombrar la conversación: " + error);
                return true;
            }
            refreshConversations();
            result("Conversación renombrada a «" + args.simplified().left(80) + "».");
            return true;
        }

        if (name == "historial" || name == "history") {
            if (!store_) return true;
            QStringList lines{"Conversaciones guardadas:"};
            int index = 1;
            const auto activeId = store_->active().value("id").toString();
            for (const auto &item : store_->list()) {
                const auto id = item.value("id").toString();
                const auto count = item.value("messages").toArray().size();
                lines.append(QString("%1. %2%3 (%4 mensajes)")
                                 .arg(index++)
                                 .arg(id == activeId ? "● " : "○ ")
                                 .arg(item.value("title").toString())
                                 .arg(count));
            }
            result(lines.join("\n"));
            return true;
        }

        if (name == "olvidar" || name == "forget") {
            if (!store_ || backend_.busy() || agentActive_) {
                fail("Espera a que termine la tarea actual para olvidar la memoria.");
                return true;
            }
            const auto fields = store_->memory().keys();
            if (fields.isEmpty()) {
                result("Esta conversación no tiene datos recordados.");
                return true;
            }
            QString error;
            if (!store_->forgetMemory(fields, &error)) {
                fail("No se pudo olvidar la memoria: " + error);
                return true;
            }
            status_->setText("Genesys Desktop Agent ha olvidado la memoria de esta conversación.");
            updateSend();
            result("Memoria olvidada: " + fields.join(", ") + ". Los mensajes se conservan.");
            return true;
        }

        if (name == "compartir" || name == "share") {
            bool valid = true;
            const bool enabled = parseToggle(args, shareMemory_->isChecked(), &valid);
            if (!valid) {
                fail("Uso: /compartir [on|off]. Sin argumentos alterna la memoria compartida.");
                return true;
            }
            shareMemory_->setChecked(enabled);
            result(enabled ? "Memoria compartida entre conversaciones activada."
                           : "Memoria compartida entre conversaciones desactivada.");
            return true;
        }

        if (name == "proyecto" || name == "carpeta" || name == "project") {
            if (args.isEmpty()) {
                if (projectRoot_.isEmpty()) {
                    result("No hay carpeta de proyecto seleccionada. Usa /proyecto <ruta> o Proyecto → Elegir carpeta….");
                } else {
                    const auto listing = FileTools::listDirectory(projectRoot_);
                    result("Carpeta del proyecto: " + projectRoot_ + "\n" + listing.text);
                }
                return true;
            }
            if (backend_.busy() || agentActive_) {
                fail("Espera a que termine la tarea actual para cambiar de proyecto.");
                return true;
            }
            auto candidate = args.trimmed();
            if (candidate == "~") candidate = QDir::homePath();
            else if (candidate.startsWith("~/")) candidate = QDir::home().filePath(candidate.mid(2));
            if (candidate.startsWith('"') && candidate.endsWith('"') && candidate.size() > 1)
                candidate = candidate.mid(1, candidate.size() - 2);
            const QFileInfo info(candidate);
            if (!info.exists() || !info.isDir()) {
                fail("No existe la carpeta indicada: " + candidate);
                return true;
            }
            projectRoot_ = info.absoluteFilePath();
            const auto listing = FileTools::listDirectory(projectRoot_);
            status_->setText("Carpeta del proyecto actualizada.");
            result("Carpeta del proyecto: " + projectRoot_ + "\n" + listing.text);
            return true;
        }

        if (name == "indexar" || name == "index") {
            if (projectRoot_.isEmpty()) {
                fail("Elige primero una carpeta con /proyecto <ruta> o Proyecto → Elegir carpeta….");
                return true;
            }
            if (backend_.busy() || agentActive_) {
                fail("Espera a que termine la tarea actual para indexar el proyecto.");
                return true;
            }
            if (!backend_.supportsIndexing()) {
                fail("El motor aún no está listo para indexar. Espera a que cargue el modelo.");
                return true;
            }
            if (!backend_.indexProject(projectRoot_)) {
                fail("No se pudo iniciar la indexación del proyecto.");
                return true;
            }
            result("Indexando el proyecto: " + projectRoot_);
            return true;
        }

        if (name == "voz" || name == "speak" || name == "leer") {
            bool valid = true;
            const bool enabled = parseToggle(args, speechAction_->isChecked(), &valid);
            if (!valid) {
                fail("Uso: /voz [on|off]. Sin argumentos alterna la lectura en voz alta.");
                return true;
            }
            speechAction_->setChecked(enabled);
            result(enabled ? "Lectura en voz alta activada." : "Lectura en voz alta desactivada.");
            return true;
        }

        if (name == "razonamiento" || name == "think" || name == "thinking") {
            if (!showThinking_) {
                fail("El control de razonamiento no está disponible.");
                return true;
            }
            bool valid = true;
            const bool enabled = parseToggle(args, showThinking_->isChecked(), &valid);
            if (!valid) {
                fail("Uso: /razonamiento [on|off]. Sin argumentos alterna la visualización del razonamiento.");
                return true;
            }
            showThinking_->setChecked(enabled);
            result(enabled ? "Razonamiento desplegado." : "Razonamiento oculto.");
            return true;
        }

        if (name == "exportar" || name == "mv2") {
#ifdef GENESYS_UI_MV2
            if (backend_.busy() || agentActive_) {
                fail("Espera a que termine la tarea actual para exportar la conversación.");
                return true;
            }
            result("Abriendo el guardado de memoria MV2…");
            QTimer::singleShot(0, this, [this] { exportConversationMv2(); });
#else
            fail("La exportación MV2 no está disponible en esta compilación.");
#endif
            return true;
        }

        if (name == "config") {
            const auto model = currentConfiguredModel();
            QStringList lines;
            lines.append("Configuración actual de Genesys Desktop Agent:");
            lines.append("Versión: " + QString(GENESYS_VERSION));
            lines.append("Motor: " + engineName_ + " · dispositivo preferido: " + backend_.preferredBackend());
            lines.append("Modelo: " + (model.isEmpty() ? QString("(ninguno)") : model));
            lines.append("Carpeta de modelos: " + defaultModelDirectory());
            lines.append("Datos de la app: " + previewDirectory());
#ifdef GENESYS_UI_MV2
            lines.append("Memoria Memvid: " + memvidDirectory());
#endif
            lines.append("Proyecto: " + (projectRoot_.isEmpty() ? QString("(ninguno)") : projectRoot_));
            lines.append("Memoria compartida: " + QString(shareMemory_->isChecked() ? "activada" : "desactivada"));
            lines.append("Permisos del agente: " + agentPermissions_.summary());
            lines.append("Modo herramientas: " + QString(agentButton_->isChecked() ? "activado" : "desactivado"));
            lines.append("Servidor MCP: " + (mcpServerValue().isEmpty() ? QString("(sin configurar)") : mcpServerValue()));
            result(lines.join("\n"));
            return true;
        }

        if (name == "estado" || name == "status") {
            QStringList lines;
            lines.append("Estado de Genesys Desktop Agent:");
            lines.append("Actividad: " + robotActivityText());
            lines.append("Motor listo: " + QString(backend_.ready() ? "sí" : "no"));
            lines.append("Motor: " + engineName_ + " · dispositivo preferido: " + backend_.preferredBackend());
            if (!backend_.readyStatus().isEmpty()) lines.append("Modelo/estado: " + backend_.readyStatus());
            lines.append("Tarea en curso: " + QString(backend_.busy() ? "sí" : "no"));
            lines.append("Proyecto: " + (projectRoot_.isEmpty() ? QString("(ninguno)") : projectRoot_));
            lines.append("Permisos del agente: " + agentPermissions_.summary());
#ifdef GENESYS_UI_MV2
            lines.append("Memoria Memvid: " + memvidDirectory());
            QByteArray output;
            QString error;
            if (runMemvid({"status", "--memory-dir", memvidDirectory()}, &output, &error)) {
                const auto body = QJsonDocument::fromJson(output.trimmed()).object();
                lines.append(QString("Memvid · %1 entradas · %2 segmentos MV2")
                                 .arg(body.value("entries").toInt())
                                 .arg(body.value("knowledge_segments").toInt()));
            } else {
                lines.append("Memvid: " + error);
            }
#endif
            result(lines.join("\n"));
            return true;
        }

        if (name == "salir" || name == "exit" || name == "quit") {
            result("Cerrando Genesys Desktop Agent…");
            QTimer::singleShot(0, [] { QCoreApplication::quit(); });
            return true;
        }

        fail("Comando desconocido: /" + name + ". Escribe /ayuda para ver la lista completa de comandos.");
        return true;
    }

    void submit() {
        const auto text = input_->toPlainText().trimmed();
        if (text.startsWith('/')) {
            input_->clear();
            handleSlashCommand(text);
            return;
        }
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
            "Genesys Desktop Agent dejará de usar los datos recordados de esta conversación.\n"
            "Los mensajes seguirán visibles, pero no se recuperarán como memoria.",
            QMessageBox::Yes | QMessageBox::No, QMessageBox::No);
        if (choice != QMessageBox::Yes) return;
        QString error;
        if (!store_->forgetMemory(fields, &error)) {
            QMessageBox::warning(this, "Olvidar memoria", error);
            return;
        }
        status_->setText("Genesys Desktop Agent ha olvidado la memoria de esta conversación.");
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
        responseAvatar_.clear();
        updateAvatar();
        setMetrics("Respuesta");
        firstVisibleMs_ = -1;
        turnTimer_.start();
        if (!backend_.sendChat(text, history, memory, forgotten,
                               active.value("id").toString(), shared)) {
            turnTimer_.invalidate();
            return;
        }
        liveExpanded_ = true;
        draftStart_ = history_->document()->characterCount() - 1;
        draftTimer_.start();
        refreshDraft();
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
        if (agentSteps_.size() >= 8) {
            append("error", "Se alcanzó el límite de ocho operaciones. Revisa los resultados antes de continuar.");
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
        if (!backend_.sendPlan(ToolProposal::systemPrompt(agentPermissions_), text,
                               QUuid::createUuid().toString(QUuid::WithoutBraces),
                               AgentTools::planSchema(agentPermissions_))) {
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
        if (!AgentTools::permissionEnabled(proposal.name, agentPermissions_)) {
            append("error", "La herramienta «" + proposal.name +
                                "» no está permitida en Proyecto → Permisos del agente….");
            finishAgent(); return;
        }
        AgentTools::ToolSpec spec;
        AgentTools::findSpec(proposal.name, &spec);
        const auto signature = QJsonDocument(QJsonObject{{"tool", proposal.name}, {"args", proposal.args}}).toJson(QJsonDocument::Compact);
        if (agentSignatures_.contains(signature)) {
            append("error", "El modelo repitió una herramienta ya ejecutada; se detuvo el agente.");
            finishAgent(); return;
        }
        const auto context = agentContext();
        if (spec.confirm) {
            QMessageBox confirm(QMessageBox::Question, "Confirmar herramienta",
                                "Genesys Desktop Agent propone «" + proposal.name + "».\nProyecto: " + projectRoot_ +
                                    "\n\n" + AgentTools::preview(proposal.name, proposal.args, context),
                                QMessageBox::Yes | QMessageBox::No, this);
            confirm.setDefaultButton(QMessageBox::No);
            if (confirm.exec() != QMessageBox::Yes) {
                append("error", "Herramienta cancelada por el usuario.");
                finishAgent(); return;
            }
        }
        agentSignatures_.insert(signature);
        const auto result = AgentTools::execute(proposal.name, proposal.args, context);
        const auto shown = result.title.isEmpty() ? proposal.name : proposal.name + " · " + result.title;
        if (!append(result.ok ? "tool" : "error", shown + "\n" + result.text)) { finishAgent(); return; }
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
            dictationButton_->setToolTip("Espera a que termine la transcripción.");
            dictationButton_->setEnabled(false);
            status_->setText("Terminando el dictado…");
            return;
        }
        status_->setText("Escuchando… Pulsa Terminar dictado cuando acabes.");
        dictation_.start(QCoreApplication::applicationDirPath() + "/genesys-da-dictate", QStringList{});
    }
    void showAvatar(const QString &asset, const QString &description) {
        if (avatar_->property("asset").toString() == asset) return;
        avatar_->setProperty("asset", asset);
        avatar_->setAccessibleName(description);
        const auto ratio = avatar_->devicePixelRatioF();
        auto image = QPixmap(QStringLiteral(":/genesys-da/") + asset).scaled(avatar_->size() * ratio, Qt::KeepAspectRatio,
                                                       Qt::SmoothTransformation);
        image.setDevicePixelRatio(ratio);
        avatar_->setPixmap(image);
    }
    enum class ReplyKind { Found, NotFound, Refusing };

    static ReplyKind classifyReply(const QString &text) {
        auto answer = MessageContent::splitModelReply(text).answer;
        answer = answer.normalized(QString::NormalizationForm_D);
        answer.remove(QRegularExpression("[\\x{0300}-\\x{036f}]"));
        answer = answer.toLower().simplified();
        if (answer.isEmpty()) return ReplyKind::Found;
        static const QRegularExpression notFound(QStringLiteral(
            "\\b(?:no (?:encontre|encontro|encuentro|he encontrado|se encontro|se ha encontrado|"
            "pude encontrar|puedo encontrar|logre encontrar|logro encontrar|pudo encontrar|"
            "localice|puedo localizar|pude localizar|se localizo|dispone|dispongo|tengo|"
            "hay|aparece|figura|se menciona|se encuentra|cuento con|conozco|se|lo se))\\b"
            "|\\b(?:no tengo|no hay|sin) (?:informacion|datos|resultados|acceso a (?:esa |la |esta )?informacion)\\b"
            "|\\bno dispongo de (?:informacion|datos)\\b"
            "|\\bno esta (?:disponible|en (?:el|la|los|las|mi))\\b"
            "|\\bno puedo (?:localizar|encontrar|acceder a (?:esa |la |esta )?informacion|"
            "obtener (?:esa |la |esta )?informacion)\\b"
            "|\\b(?:no quiero|no voy a) (?:buscar|localizar|encontrar|proporcionar|compartir) "
            "(?:esa |la |esta )?informacion\\b"));
        if (notFound.match(answer).hasMatch()) return ReplyKind::NotFound;
        static const QRegularExpression refusing(QStringLiteral(
            "\\b(?:no puedo (?:ayudar|ayudarte|hacer|proporcionar|suministrar|facilitar|"
            "cumplir|responder|contestar|participar|generar|crear|revelar|compartir|"
            "dar(?:te|le)? (?:esa |esta |la )?informacion)|"
            "no voy a (?:ayudar|ayudarte|hacer|proporcionar|responder|participar|generar|compartir)|"
            "no quiero (?:ayudar|ayudarte|hacer|responder|contestar|participar)|"
            "me niego|no me es posible|lo siento,? pero no|"
            "no estoy autorizado|no tengo permitido|no debo|"
            "como (?:modelo|ia|asistente)(?: de lenguaje)? no puedo)\\b"));
        if (refusing.match(answer).hasMatch()) return ReplyKind::Refusing;
        return ReplyKind::Found;
    }

    static QString replyAvatarAsset(const QString &text) {
        switch (classifyReply(text)) {
        case ReplyKind::NotFound: return QStringLiteral("not-found");
        case ReplyKind::Refusing: return QStringLiteral("refusing");
        default: return QStringLiteral("found");
        }
    }

    static QString replyAvatarDescription(const QString &text) {
        switch (classifyReply(text)) {
        case ReplyKind::NotFound: return QStringLiteral("Genesys Desktop Agent no encuentra la información");
        case ReplyKind::Refusing: return QStringLiteral("Genesys Desktop Agent se niega a responder");
        default: return QStringLiteral("Genesys Desktop Agent ha encontrado un resultado");
        }
    }

    void updateAvatar() {
        if (dictation_.state() == QProcess::Running) {
            showAvatar("waiting", "Genesys Desktop Agent está en espera del dictado");
            return;
        }
        if (backend_.activity() == Backend::Activity::Ready && !responseAvatar_.isEmpty()) {
            if (responseAvatar_ == "not-found")
                showAvatar("not-found", "Genesys Desktop Agent no encuentra la información");
            else if (responseAvatar_ == "refusing")
                showAvatar("refusing", "Genesys Desktop Agent se niega a responder");
            else
                showAvatar("found", "Genesys Desktop Agent ha encontrado un resultado");
            return;
        }
        switch (backend_.activity()) {
        case Backend::Activity::Offline:
        case Backend::Activity::Ready:
            showAvatar("waiting", "Genesys Desktop Agent está en espera");
            break;
        case Backend::Activity::Loading:
        case Backend::Activity::Generating:
        case Backend::Activity::Indexing:
            showAvatar("thinking", "Genesys Desktop Agent está pensando");
            break;
        }
    }
    void setMetrics(const QString &text) {
        metrics_->setText(text);
        fitMetrics();
    }
    void fitMetrics() {
        if (!metrics_) return;
        const int available = width() - layout()->contentsMargins().left() - layout()->contentsMargins().right();
        metrics_->setMinimumHeight(metrics_->heightForWidth(qMax(1, available)) + 6);
    }
    void resizeEvent(QResizeEvent *event) override {
        QWidget::resizeEvent(event);
        fitMetrics();
        if (history_ && store_ && store_->active().value("messages").toArray().isEmpty()
            && event->oldSize().width() != event->size().width()) render();
    }

    int currentFrame() const {
        if (firstVisibleMs_ >= 0) return 3;
        const auto elapsed = turnTimer_.elapsed();
        if (elapsed < 1500) return 0;
        return (elapsed - 1500) % 4000 < 3200 ? 1 : 2;
    }
    void refreshDraft() {
        if (draftStart_ < 0 || !turnTimer_.isValid()) return;
        draftDirty_ = false;
        draftFrame_ = currentFrame();
        const auto reply = MessageContent::splitModelReply(partialReply_);
        const bool answering = firstVisibleMs_ >= 0;
        const auto stage = answering ? "Resultado encontrado" : "Pensando…";
        auto html = QString("<img src='genesys-da-state:%1' width='60' height='60' style='vertical-align:middle'>"
                            "&nbsp; <b style='color:#d8c8ff'>Genesys Desktop Agent</b> · <span style='color:#c6b7ff'>%2</span>")
                        .arg(draftFrame_).arg(stage);
        if (!reply.thinking.isEmpty()) {
            html += QString("<p><a style='color:#c6b7ff' href='genesys-da-live:thinking'>%1 razonamiento</a></p>")
                        .arg(liveExpanded_ ? "▾ Ocultar" : "▸ Mostrar");
            if (liveExpanded_) html += "<p style='color:#b4bdd5'>" +
                reply.thinking.toHtmlEscaped().replace('\n', "<br>") + "</p>";
        }
        if (answering) html += "<p style='color:#eef0ff'>" +
            reply.answer.toHtmlEscaped().replace('\n', "<br>") + "</p>";

        // Only replace the temporary tail. Keep the saved transcript and scroll position intact.
        auto *scroll = history_->verticalScrollBar();
        const int position = scroll->value();
        const bool follow = position >= scroll->maximum() - 4;
        QTextCursor cursor(history_->document());
        cursor.beginEditBlock();
        cursor.setPosition(draftStart_);
        cursor.movePosition(QTextCursor::End, QTextCursor::KeepAnchor);
        cursor.removeSelectedText();
        cursor.insertBlock(QTextBlockFormat(), QTextCharFormat());
        cursor.insertHtml(html);
        cursor.endEditBlock();
        history_->document()->documentLayout()->documentSize();
        scroll->setValue(follow ? scroll->maximum() : position);
    }
    void hideDraft() {
        draftTimer_.stop();
        partialReply_.clear();
        if (draftStart_ < 0) return;
        QTextCursor cursor(history_->document());
        cursor.setPosition(draftStart_);
        cursor.movePosition(QTextCursor::End, QTextCursor::KeepAnchor);
        cursor.removeSelectedText();
        draftStart_ = -1;
    }
    void updateSend() {
        if (!backend_.busy()) hideDraft();
        updateAvatar();
        updateEngineMenu();
        const bool available = store_ && !backend_.busy() && !agentActive_;
        const bool dictating = dictation_.state() != QProcess::NotRunning;
#ifdef GENESYS_UI_MV2
        importMv2_->setEnabled(available && !dictating);
        searchMv2_->setEnabled(available && !dictating);
        exportMv2_->setEnabled(available && !dictating);
        learnBooks_->setEnabled(available && !dictating);
        searchMemvid_->setEnabled(available && !dictating);
        reindexMemvid_->setEnabled(available && !dictating);
#endif
        send_->setEnabled(available && backend_.canSend() && !dictating);
        dictationButton_->setText(dictating ? "Terminar dictado" : "Dictar");
        dictationButton_->setToolTip(dictating ? "Termina la grabación y añade la transcripción al borrador."
                                               : "Graba tu voz para convertirla en texto en este equipo.");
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
        modelsButton_->setEnabled(!backend_.busy() && !agentActive_);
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
    QAction *agentPermissionsButton_ = nullptr;
    AgentTools::Permissions agentPermissions_;
    QString mcpServer_;
    QAction *cancelButton_ = nullptr;
#ifdef GENESYS_UI_MV2
    QAction *importMv2_ = nullptr;
    QAction *searchMv2_ = nullptr;
    QAction *exportMv2_ = nullptr;
    QAction *learnBooks_ = nullptr;
    QAction *searchMemvid_ = nullptr;
    QAction *reindexMemvid_ = nullptr;
    QVector<Mv2Conversation> pendingMv2Conversations_;
#endif
    QAction *modelsButton_ = nullptr;
    QAction *showThinking_ = nullptr;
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
    QTimer draftTimer_;
    int draftStart_ = -1;
    int draftFrame_ = -1;
    bool draftDirty_ = false;
    bool liveExpanded_ = true;
    QString responseAvatar_;
    QLabel *avatar_ = nullptr;
    QElapsedTimer turnTimer_;
    qint64 firstVisibleMs_ = -1;
    QLabel *metrics_ = nullptr;
    bool expandThinking_ = false;
    QSet<QString> thinkingOverrides_;
};

int main(int argc, char **argv) {
    QApplication app(argc, argv);
    QApplication::setApplicationName("Genesys Desktop Agent");
    QApplication::setApplicationVersion(GENESYS_VERSION);
    QApplication::setWindowIcon(QIcon(":/genesys-da/app"));
    ChatWindow window;
    window.show();
    return app.exec();
}
