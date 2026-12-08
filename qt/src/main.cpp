#include "backend.h"
#include "conversations.h"
#include "message_content.h"
#include "file_tools.h"
#include "tool_proposal.h"
#include "model_dialog.h"

#include <QApplication>
#include <QCloseEvent>
#include <QComboBox>
#include <QBuffer>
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
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QSaveFile>
#include <QScrollBar>
#include <QSignalBlocker>
#include <QStandardPaths>
#include <QSet>
#include <QTextBrowser>
#include <QTextDocument>
#include <QUuid>
#include <QVBoxLayout>
#include <QWidget>
#include <memory>
#include <functional>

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
        setWindowTitle("JULIA · Vista previa Qt");
        resize(560, 740);
        setMinimumSize(360, 460);
        setObjectName("window");
        auto *root = new QVBoxLayout(this);
        root->setContentsMargins(22, 22, 22, 22);
        root->setSpacing(14);
        auto *heading = new QHBoxLayout;
        auto *badge = new QLabel("J");
        badge->setObjectName("badge");
        badge->setAlignment(Qt::AlignCenter);
        badge->setFixedSize(44, 44);
        auto *titles = new QVBoxLayout;
        auto *title = new QLabel("JULIA"); title->setObjectName("title");
        auto *subtitle = new QLabel("Tu asistente local"); subtitle->setObjectName("muted");
        titles->addWidget(title); titles->addWidget(subtitle);
        auto *retry = new QPushButton("Reintentar");
        modelsButton_ = new QPushButton("Modelos…");
        modelsButton_->setToolTip("Consultar, descargar y seleccionar modelos");
        cancelButton_ = new QPushButton("Cancelar");
        cancelButton_->setToolTip("Cancelar la tarea y detener el motor; puedes reiniciarlo después");
        connect(cancelButton_, &QPushButton::clicked, this, [this] { backend_.cancel(); });
        retry->setToolTip("Volver a iniciar el motor local");
        connect(retry, &QPushButton::clicked, this, [this] { backend_.start(backendPath()); });
        heading->addWidget(badge); heading->addLayout(titles); heading->addStretch(); heading->addWidget(modelsButton_); heading->addWidget(cancelButton_); heading->addWidget(retry);
        root->addLayout(heading);
        auto *conversationsRow = new QHBoxLayout;
        conversations_ = new QComboBox;
        conversations_->setAccessibleName("Conversaciones");
        newConversation_ = new QPushButton("Nueva");
        renameConversation_ = new QPushButton("Renombrar");
        conversationsRow->addWidget(conversations_, 1);
        conversationsRow->addWidget(newConversation_);
        conversationsRow->addWidget(renameConversation_);
        root->addLayout(conversationsRow);
        auto *toolsRow = new QHBoxLayout;
        folderButton_ = new QPushButton("Ver carpeta…");
        folderButton_->setToolTip("Seleccionar una carpeta y mostrar su contenido en la conversación");
        readButton_ = new QPushButton("Leer archivo…");
        createButton_ = new QPushButton("Crear archivo…");
        indexButton_ = new QPushButton("Indexar proyecto");
        indexButton_->setToolTip("Guardar un índice local del proyecto para consultar su contenido");
        agentButton_ = new QPushButton("Modo herramientas");
        agentButton_->setCheckable(true);
        agentButton_->setToolTip("El modelo propone herramientas; debes confirmar cada operación");
        toolsRow->addWidget(folderButton_); toolsRow->addWidget(readButton_); toolsRow->addWidget(createButton_); toolsRow->addStretch();
        root->addLayout(toolsRow);
        auto *modesRow = new QHBoxLayout;
        modesRow->addWidget(indexButton_); modesRow->addWidget(agentButton_); modesRow->addStretch();
        root->addLayout(modesRow);
        status_ = new QLabel("Preparando JULIA…");
        status_->setObjectName("status"); status_->setWordWrap(true);
        root->addWidget(status_);
        history_ = new QTextBrowser;
        history_->setOpenExternalLinks(false);
        history_->setObjectName("history");
        history_->setAccessibleName("Conversación");
        root->addWidget(history_, 1);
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
        composer->addWidget(input_, 1); composer->addWidget(imageButton_); composer->addWidget(send_);
        root->addLayout(composer);
        auto *note = new QLabel("Vista previa: el historial se guarda por separado del MVP.");
        note->setObjectName("muted"); note->setWordWrap(true); root->addWidget(note);
        setStyleSheet(R"(
            QWidget#window { background: #17191e; color: #f3f2f1; font-family: 'Ubuntu'; font-size: 14px; }
            QLabel#badge { background: #e95420; border-radius: 14px; font-size: 23px; font-weight: bold; color: white; }
            QLabel#title { font-size: 20px; font-weight: bold; letter-spacing: 1px; }
            QLabel#muted { color: #acabb3; font-size: 12px; }
            QLabel#status { color: #f5bb9e; background: #30231f; border-radius: 10px; padding: 9px 12px; }
            QTextBrowser#history { background: #20232a; border: 1px solid #343740; border-radius: 14px; padding: 12px; }
            QPlainTextEdit { background: #262932; color: #fff; border: 1px solid #444753; border-radius: 12px; padding: 10px; }
            QPushButton { background: #353841; color: #f5f5f5; border: 0; border-radius: 10px; padding: 10px 14px; }
            QPushButton:hover { background: #484b56; }
            QPushButton#send { background: #e95420; font-weight: bold; }
            QPushButton#send:hover { background: #fa6b35; }
            QPushButton:disabled { background: #414047; color: #929096; }
        )");
        connect(send_, &QPushButton::clicked, this, [this] { submit(); });
        connect(modelsButton_, &QPushButton::clicked, this, [this] {
            auto base = qEnvironmentVariable("JULIA_HOME");
            if (base.isEmpty()) base = QDir::homePath() + "/.local/share/julia";
            auto directory = qEnvironmentVariable("JULIA_MODEL_DIR");
            if (directory.isEmpty()) directory = QDir(base).filePath("models");
            ModelDialog dialog(modelDownloaderPath(), directory, backend_.supportsModelSelection(), this);
            connect(&dialog, &ModelDialog::modelSelected, this, [this](const QString &path) {
                if (!backend_.switchModel(path)) status_->setText("No se pudo cambiar de modelo; comprueba que el motor C++ esté listo.");
            });
            dialog.exec();
        });
        connect(imageButton_, &QPushButton::clicked, this, [this] { attachImage(); });
        connect(indexButton_, &QPushButton::clicked, this, [this] {
            if (!backend_.supportsIndexing() || !ensureProject()) return;
            if (!append("user", "Indexar proyecto: " + projectRoot_)) return;
            if (!backend_.indexProject(projectRoot_)) append("error", "No se pudo iniciar la indexación.");
        });
        connect(folderButton_, &QPushButton::clicked, this, [this] {
            if (!store_ || backend_.busy()) return;
            const auto directory = QFileDialog::getExistingDirectory(this, "Selecciona una carpeta");
            if (directory.isEmpty()) return;
            projectRoot_ = directory;
            const auto result = FileTools::listDirectory(directory);
            if (!append("user", "Mostrar contenido de la carpeta: " + directory)) return;
            append(result.ok ? "tool" : "error", result.text);
        });
        connect(readButton_, &QPushButton::clicked, this, [this] {
            if (!ensureProject()) return;
            const auto path = QFileDialog::getOpenFileName(this, "Leer archivo del proyecto", projectRoot_);
            if (path.isEmpty()) return;
            const auto relative = QDir(projectRoot_).relativeFilePath(path);
            const auto result = FileTools::readFile(projectRoot_, relative);
            if (!append("user", "Leer archivo: " + relative)) return;
            append(result.ok ? "tool" : "error", result.text);
        });
        connect(createButton_, &QPushButton::clicked, this, [this] {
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
        connect(newConversation_, &QPushButton::clicked, this, [this] {
            QString error;
            if (!store_ || !store_->create("Nueva conversación", &error)) {
                QMessageBox::warning(this, "Conversaciones", "No se pudo crear la conversación: " + error);
                return;
            }
            refreshConversations(); render();
        });
        connect(renameConversation_, &QPushButton::clicked, this, [this] {
            if (!store_) return;
            bool accepted = false;
            const auto title = QInputDialog::getText(this, "Renombrar conversación", "Título:", QLineEdit::Normal,
                                                      store_->active().value("title").toString(), &accepted);
            if (!accepted) return;
            QString error;
            if (!store_->setTitle(title, &error)) QMessageBox::warning(this, "Conversaciones", error);
            refreshConversations();
        });
        connect(conversations_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this](int index) {
            if (store_ && index >= 0 && store_->select(conversations_->itemData(index).toString())) render();
        });
        connect(&backend_, &Backend::statusChanged, status_, &QLabel::setText);
        connect(&backend_, &Backend::stateChanged, this, [this] { updateSend(); });
        connect(&backend_, &Backend::answerReceived, this, [this](const QString &text) { append("assistant", text); });
        connect(&backend_, &Backend::requestFailed, this, [this](const QString &text) { append("error", text); finishAgent(); });
        connect(&backend_, &Backend::planReceived, this, [this](const QString &text) { handlePlan(text); });
        connect(&backend_, &Backend::indexCompleted, this, [this](const QString &text) { append("tool", text); });
        load();
        updateSend();
        backend_.setIndexDirectory(previewDirectory() + "/index");
        backend_.start(backendPath());
    }

private:
    bool ensureProject() {
        if (!store_ || backend_.busy()) return false;
        if (!projectRoot_.isEmpty()) return true;
        projectRoot_ = QFileDialog::getExistingDirectory(this, "Selecciona una carpeta de proyecto");
        return !projectRoot_.isEmpty();
    }
    static QString backendPath() {
        const auto value = qEnvironmentVariable("JULIA_BACKEND");
        return value.isEmpty() ? QStringLiteral("julia-backend") : value;
    }
    static QString modelDownloaderPath() {
        const auto configured = qEnvironmentVariable("JULIA_MODEL_DOWNLOADER");
        if (!configured.isEmpty()) return configured;
        const auto base = QCoreApplication::applicationDirPath();
        for (const auto &candidate : {base + "/engine/julia-model-download", base + "/julia-model-download"})
            if (QFileInfo(candidate).isExecutable()) return candidate;
        return QStringLiteral("julia-model-download");
    }
    static QString previewDirectory() {
        auto dir = qEnvironmentVariable("JULIA_QT_HOME");
        if (dir.isEmpty()) dir = QStandardPaths::writableLocation(QStandardPaths::GenericDataLocation) + "/julia-qt-preview";
        QDir().mkpath(dir);
        QFile::setPermissions(dir, QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner);
        return dir;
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
    void render() {
        QString html;
        const auto messages = store_ ? store_->active().value("messages").toArray() : QJsonArray();
        if (messages.isEmpty()) html = "<p style='color:#aaa'>Hola, soy JULIA. ¿En qué puedo ayudarte?</p>";
        for (const auto &value : messages) {
            const auto item = value.toObject();
            const auto role = item.value("role").toString();
            const auto name = role == "user" ? "Tú" : role == "error" ? "Aviso" : "JULIA";
            const auto color = role == "user" ? "#ffab80" : role == "error" ? "#ff8b8b" : "#d8c8ff";
            const auto blocks = item.value("blocks").isArray() ? item.value("blocks").toArray() : MessageContent::fromText(item.value("text").toString());
            for (const auto &value : blocks) {
                const auto block = value.toObject();
                if (block.value("type").toString() != "image") continue;
                const auto encoded = block.value("data").toString().toLatin1();
                if (encoded.size() > 7 * 1024 * 1024) continue;
                const auto image = decodeImage(QByteArray::fromBase64(encoded));
                if (!image.isNull()) history_->document()->addResource(QTextDocument::ImageResource,
                    QUrl("julia-image:" + block.value("id").toString()), image);
            }
            html += QString("<p style='margin-top:16px'><b style='color:%1'>%2</b></p>").arg(color, name);
            html += MessageContent::asHtml(blocks);
        }
        history_->setHtml(html);
        history_->verticalScrollBar()->setValue(history_->verticalScrollBar()->maximum());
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
    void submitText(const QString &text, bool clearInput) {
        if (text.isEmpty() || !store_ || backend_.busy()) return;
        if (agentButton_->isChecked()) {
            if (!backend_.ready()) { status_->setText("Espera a que el motor esté listo para usar herramientas."); return; }
            if (!ensureProject()) return;
            if (!append("user", text)) return;
            if (clearInput) input_->clear();
            agentTask_ = text; agentSteps_ = {}; agentSignatures_.clear(); agentActive_ = true;
            requestPlan();
            return;
        }
        if (!backend_.canSend()) {
            status_->setText("El motor no está disponible. Pulsa Reintentar para enviar este mensaje.");
            return;
        }
        const auto history = store_->active().value("messages").toArray();
        if (!append("user", text)) return;
        if (clearInput) input_->clear();
        if (!backend_.sendChat(text, history)) return;
    }
    void finishAgent() {
        agentActive_ = false;
        agentSteps_ = {};
        agentSignatures_.clear();
        if (backend_.ready()) status_->setText("Lista");
        updateSend();
    }
    void requestPlan() {
        if (!agentActive_) return;
        if (agentSteps_.size() >= 4) {
            append("error", "Se alcanzó el límite de cuatro operaciones. Revisa los resultados antes de continuar.");
            finishAgent(); return;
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
            append("assistant", proposal.text);
            finishAgent(); return;
        }
        const auto signature = QJsonDocument(QJsonObject{{"tool", proposal.name}, {"args", proposal.args}}).toJson(QJsonDocument::Compact);
        if (agentSignatures_.contains(signature)) {
            append("error", "El modelo repitió una herramienta ya ejecutada; se detuvo el agente.");
            finishAgent(); return;
        }
        const auto path = proposal.args.value("path").toString();
        QMessageBox confirm(QMessageBox::Question, "Confirmar herramienta",
                            "El modelo propone «" + proposal.name + "».\nProyecto: " + projectRoot_ + "\nRuta: " + path,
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
        agentSteps_.append(QJsonObject{{"tool", proposal.name}, {"ok", result.ok}, {"resultado", result.text.left(8000)}});
        requestPlan();
    }
    void updateSend() {
        const bool available = store_ && !backend_.busy() && !agentActive_;
        send_->setEnabled(available && backend_.canSend());
        conversations_->setEnabled(available);
        newConversation_->setEnabled(available);
        renameConversation_->setEnabled(available);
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
    std::unique_ptr<Conversations> store_;
    QComboBox *conversations_ = nullptr;
    QPushButton *newConversation_ = nullptr;
    QPushButton *renameConversation_ = nullptr;
    QPushButton *imageButton_ = nullptr;
    QPushButton *folderButton_ = nullptr;
    QPushButton *readButton_ = nullptr;
    QPushButton *createButton_ = nullptr;
    QPushButton *indexButton_ = nullptr;
    QString projectRoot_;
    QPushButton *agentButton_ = nullptr;
    QPushButton *cancelButton_ = nullptr;
    QPushButton *modelsButton_ = nullptr;
    bool agentActive_ = false;
    QString agentTask_;
    QJsonArray agentSteps_;
    QSet<QByteArray> agentSignatures_;
    QTextBrowser *history_ = nullptr;
    QPlainTextEdit *input_ = nullptr;
    QPushButton *send_ = nullptr;
    QLabel *status_ = nullptr;
};

int main(int argc, char **argv) {
    QApplication app(argc, argv);
    QApplication::setApplicationName("JULIA Qt preview");
    ChatWindow window;
    window.show();
    return app.exec();
}
