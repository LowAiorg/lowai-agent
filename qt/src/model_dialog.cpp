#include "model_dialog.h"

#include <QComboBox>
#include <QDir>
#include <QFileDialog>
#include <QFileInfo>
#include <QHBoxLayout>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLabel>
#include <QPixmap>
#include <QProgressBar>
#include <QPushButton>
#include <QSet>
#include <QRegularExpression>
#include <QTimer>
#include <QVBoxLayout>

ModelDialog::ModelDialog(QString downloader, QString directory, bool canActivate,
                         const QString &backend, QWidget *parent)
    : QDialog(parent), downloader_(std::move(downloader)), directory_(std::move(directory)), canActivate_(canActivate) {
    setWindowTitle("Modelos locales");
    resize(520, 400);
    auto *root = new QVBoxLayout(this);
    auto *intro = new QHBoxLayout;
    const QPixmap illustration(":/genesys-da/waiting");
    if (!illustration.isNull()) {
        auto *picture = new QLabel;
        picture->setPixmap(illustration.scaled(114, 114, Qt::KeepAspectRatio, Qt::SmoothTransformation));
        intro->addWidget(picture);
    }
    intro->addWidget(new QLabel("Elige un modelo del catálogo o abre un GGUF local."), 1);
    root->addLayout(intro);
    modelsBox_ = new QComboBox;
    modelsBox_->setObjectName("models");
    modelsBox_->setToolTip("Elige un modelo para consultar su descripción y tamaño.");
    modelsBox_->setAccessibleName("Modelo del catálogo");
    root->addWidget(modelsBox_);
    details_ = new QLabel;
    details_->setWordWrap(true);
    root->addWidget(details_);
    auto *engineRow = new QHBoxLayout;
    engineRow->addWidget(new QLabel("Dispositivo:"));
    backendBox_ = new QComboBox;
    backendBox_->setObjectName("backend");
    backendBox_->setAccessibleName("Dispositivo de inferencia");
    backendBox_->addItem("CPU cuantizada", "cpu");
    backendBox_->addItem("OpenCL (GPU Intel)", "opencl_gen9");
    backendBox_->addItem("Automático", "auto");
    backendBox_->setToolTip("inference-engine usa CPU cuantizada por defecto. OpenCL requiere un controlador compatible.");
    const int backendIndex = qMax(0, backendBox_->findData(backend));
    backendBox_->setCurrentIndex(backendIndex);
    engineRow->addWidget(backendBox_, 1);
    root->addLayout(engineRow);
    auto *folderRow = new QHBoxLayout;
    directoryLabel_ = new QLabel;
    directoryLabel_->setWordWrap(true);
    browse_ = new QPushButton("Cambiar carpeta…");
    browse_->setToolTip("Selecciona dónde buscar y descargar los modelos.");
    folderRow->addWidget(directoryLabel_, 1); folderRow->addWidget(browse_);
    root->addLayout(folderRow);
    status_ = new QLabel("Cargando catálogo…"); status_->setWordWrap(true);
    root->addWidget(status_);
    progress_ = new QProgressBar; progress_->setRange(0, 100); progress_->setValue(0);
    root->addWidget(progress_);
    root->addStretch();
    auto *actions = new QHBoxLayout;
    download_ = new QPushButton("Descargar");
    download_->setToolTip("Descarga el modelo elegido en la carpeta indicada.");
    activate_ = new QPushButton("Verificar y usar");
    activate_->setObjectName("verify-and-use");
    activate_->setToolTip("Comprueba el SHA-256 frente al catálogo y activa el modelo.");
    confirm_ = new QPushButton("Confirmar modelo");
    confirm_->setObjectName("confirm-model");
    confirm_->setToolTip("Activa el modelo seleccionado y guarda la elección.");
    confirm_->setDefault(true);
    cancel_ = new QPushButton("Cerrar");
    auto *localModel = new QPushButton("Abrir GGUF…");
    localModel->setToolTip("Abre un archivo de modelo que ya tengas en el equipo.");
    actions->addWidget(download_); actions->addWidget(activate_); actions->addWidget(confirm_);
    actions->addWidget(localModel);
    actions->addStretch(); actions->addWidget(cancel_);
    localModel_ = localModel;
    connect(localModel, &QPushButton::clicked, this, [this] {
        if (process_.state() != QProcess::NotRunning) return;
        const auto path = QFileDialog::getOpenFileName(this, "Abrir un modelo local", directory_, "Modelo GGUF (*.gguf)");
        if (path.isEmpty()) return;
        emit modelSelected(path);
        accept();
    });
    root->addLayout(actions);
    connect(modelsBox_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this] { updateUi(); });
    connect(browse_, &QPushButton::clicked, this, [this] {
        const auto directory = QFileDialog::getExistingDirectory(this, "Carpeta para modelos", directory_);
        if (!directory.isEmpty()) { directory_ = directory; updateUi(); }
    });
    connect(download_, &QPushButton::clicked, this, [this] { startOperation(false); });
    connect(activate_, &QPushButton::clicked, this, [this] { startOperation(true); });
    connect(confirm_, &QPushButton::clicked, this, [this] {
        if (process_.state() != QProcess::NotRunning) return;
        const auto path = modelPath();
        if (path.isEmpty() || !QFileInfo(path).isFile()) {
            status_->setText("Selecciona un modelo instalado o descárgalo primero.");
            return;
        }
        QFile file(path);
        if (!file.open(QIODevice::ReadOnly) || file.read(4) != "GGUF") {
            status_->setText("El archivo seleccionado no es un modelo GGUF válido.");
            return;
        }
        emit modelSelected(path);
        accept();
    });
    connect(cancel_, &QPushButton::clicked, this, [this] { reject(); });
    connect(&process_, &QProcess::readyReadStandardOutput, this, [this] {
        stdout_.append(process_.readAllStandardOutput());
        if (stdout_.size() > 2 * 1024 * 1024) {
            stderr_ = "La respuesta del gestor de modelos es demasiado grande.";
            process_.kill();
        }
    });
    connect(&process_, &QProcess::readyReadStandardError, this, [this] {
        stderr_.append(process_.readAllStandardError());
        if (stderr_.size() > 8192) stderr_ = stderr_.right(8192);
        const auto matches = QRegularExpression("(\\d{1,3})%").globalMatch(QString::fromUtf8(stderr_));
        auto it = matches;
        int percent = -1;
        while (it.hasNext()) percent = it.next().captured(1).toInt();
        if (percent >= 0) progress_->setValue(qBound(0, percent, 100));
    });
    connect(&process_, &QProcess::errorOccurred, this, [this](QProcess::ProcessError error) {
        if (error == QProcess::FailedToStart) {
            mode_.clear(); status_->setText("No se pudo iniciar el gestor de modelos: " + process_.errorString());
            updateUi();
        }
    });
    connect(&process_, qOverload<int, QProcess::ExitStatus>(&QProcess::finished), this, &ModelDialog::finished);
    updateUi();
    startList();
}

void ModelDialog::startList() {
    mode_ = "list"; stderr_.clear(); stdout_.clear();
    process_.start(downloader_, {"--list"});
    updateUi();
}

void ModelDialog::useCpuOnly() {
    backendBox_->clear();
    backendBox_->addItem("llama.cpp (según la configuración del motor)", "cpu");
    backendBox_->setToolTip("El dispositivo depende de la configuración de llama.cpp.");
}

QString ModelDialog::selectedBackend() const {
    return backendBox_ ? backendBox_->currentData().toString() : QStringLiteral("cpu");
}

void ModelDialog::setCurrentModelPath(const QString &path) {
    currentModelPath_ = QFileInfo(path).absoluteFilePath();
    refreshModelLabels();
}

QString ModelDialog::modelPathFor(int index) const {
    if (index < 0 || index >= models_.size()) return {};
    const auto model = models_[index].toObject();
    const auto storedPath = model.value("path").toString();
    if (!storedPath.isEmpty()) return QFileInfo(storedPath).absoluteFilePath();
    return QFileInfo(QDir(directory_).filePath(
        model.value("id").toString() + ".gguf")).absoluteFilePath();
}

QString ModelDialog::modelPath() const {
    return modelPathFor(modelsBox_->currentIndex());
}

void ModelDialog::refreshModelLabels() {
    if (!modelsBox_) return;
    const auto current = currentModelPath_.isEmpty() ? QString()
        : QFileInfo(currentModelPath_).canonicalFilePath();
    for (int i = 0; i < models_.size() && i < modelsBox_->count(); ++i) {
        const auto model = models_[i].toObject();
        const auto path = modelPathFor(i);
        const auto canonical = QFileInfo(path).canonicalFilePath();
        const bool isCurrent = !current.isEmpty() && canonical == current;
        const bool installed = QFileInfo(path).isFile();
        const bool local = model.value("local").toBool() || !model.value("path").toString().isEmpty();
        auto text = model.value("name").toString();
        if (isCurrent) text += " · en uso";
        else if (local) text += " · local";
        else if (installed) text += " · instalado";
        else text += QString(" · descarga ~%1 MiB").arg(model.value("size_mb").toInt());
        modelsBox_->setItemText(i, text);
    }
}

void ModelDialog::startOperation(bool verify) {
    if (process_.state() != QProcess::NotRunning || modelsBox_->currentIndex() < 0) return;
    if (verify && !canActivate_) return;
    if (!verify && !QDir().mkpath(directory_)) { status_->setText("No se pudo crear la carpeta de modelos."); return; }
    const auto id = models_[modelsBox_->currentIndex()].toObject().value("id").toString();
    QStringList args{"--id", id, "--directory", directory_};
    if (verify) args << "--verify";
    mode_ = verify ? "verify" : "download";
    stderr_.clear(); stdout_.clear(); progress_->setValue(0);
    status_->setText(verify ? "Verificando SHA-256…" : "Descargando y verificando el modelo…");
    process_.start(downloader_, args);
    updateUi();
}

void ModelDialog::finished(int exitCode, QProcess::ExitStatus exitStatus) {
    const auto mode = mode_;
    mode_.clear();
    stdout_.append(process_.readAllStandardOutput());
    const auto output = stdout_;
    if (closeWhenDone_) { closeWhenDone_ = false; QDialog::reject(); return; }
    if (exitStatus != QProcess::NormalExit || exitCode != 0) {
        const auto detail = QString::fromUtf8(stderr_).trimmed();
        status_->setText(detail.isEmpty() ? "No se pudo completar la operación." : detail.right(1000));
    } else if (mode == "list") {
        QJsonParseError error;
        const auto doc = QJsonDocument::fromJson(output, &error);
        if (error.error != QJsonParseError::NoError || !doc.isArray() || output.size() > 2 * 1024 * 1024) {
            status_->setText("El catálogo recibido no es válido.");
        } else {
            const auto entries = doc.array();
            bool valid = true;
            const QRegularExpression idPattern("^[a-z0-9][a-z0-9.-]{0,80}$");
            for (const auto &value : entries) {
                const auto model = value.toObject();
                if (!value.isObject() || !idPattern.match(model.value("id").toString()).hasMatch() || !model.value("name").isString()) {
                    valid = false; break;
                }
            }
            if (!valid) { status_->setText("El catálogo recibido contiene entradas inválidas."); updateUi(); return; }
            models_ = entries;
            // Include any GGUF already present in the folder even when it is
            // not in the catalog. This lets the user confirm an old or custom
            // local model without re-downloading it.
            QSet<QString> known;
            for (int i = 0; i < models_.size(); ++i)
                known.insert(QFileInfo(modelPathFor(i)).canonicalFilePath());
            const auto localFiles = QDir(directory_).entryInfoList(
                {"*.gguf"}, QDir::Files | QDir::Readable, QDir::Name);
            for (const auto &info : localFiles) {
                const auto canonical = info.canonicalFilePath();
                if (known.contains(canonical)) continue;
                const auto base = info.completeBaseName();
                models_.append(QJsonObject{
                    {"id", base},
                    {"name", base.isEmpty() ? info.fileName() : base},
                    {"description", "Archivo GGUF local encontrado en la carpeta de modelos."},
                    {"size_mb", qMax<qint64>(1, info.size() / (1024 * 1024))},
                    {"path", info.absoluteFilePath()},
                    {"local", true},
                });
                known.insert(canonical);
            }
            for (const auto &value : models_) {
                const auto model = value.toObject();
                modelsBox_->addItem(model.value("name").toString(), model.value("id").toString());
            }
            refreshModelLabels();
            int selected = -1;
            const auto current = currentModelPath_.isEmpty() ? QString()
                : QFileInfo(currentModelPath_).canonicalFilePath();
            for (int i = 0; i < models_.size(); ++i) {
                if (!current.isEmpty() && QFileInfo(modelPathFor(i)).canonicalFilePath() == current) {
                    selected = i;
                    break;
                }
            }
            if (selected < 0) {
                for (int i = 0; i < models_.size(); ++i) {
                    if (QFileInfo(modelPathFor(i)).isFile()) { selected = i; break; }
                }
            }
            if (selected >= 0) modelsBox_->setCurrentIndex(selected);
            status_->setText(current.isEmpty()
                ? "Selecciona un modelo y pulsa «Confirmar modelo» o descárgalo primero."
                : "Elige un modelo instalado y pulsa «Confirmar modelo» para activarlo; «Verificar y usar» comprueba además el SHA-256.");
        }
    } else if (mode == "download") {
        progress_->setValue(100);
        if (canActivate_) {
            status_->setText("Descarga completada. Verificando y activando el modelo…");
            QTimer::singleShot(0, this, [this] { startOperation(true); });
            return;
        }
        status_->setText("Descarga verificada. Pulsa «Verificar y usar» para activar el modelo.");
    } else if (mode == "verify") {
        emit modelSelected(modelPath());
        accept();
        return;
    }
    updateUi();
}

void ModelDialog::updateUi() {
    const bool running = process_.state() != QProcess::NotRunning || !mode_.isEmpty();
    const auto index = modelsBox_->currentIndex();
    const bool selected = index >= 0 && index < models_.size();
    const auto model = selected ? models_[index].toObject() : QJsonObject();
    refreshModelLabels();
    QString detail = selected ? model.value("description").toString() + "\nTamaño aproximado: " + QString::number(model.value("size_mb").toInt()) + " MiB" : QString();
    if (selected && !currentModelPath_.isEmpty() &&
        QFileInfo(modelPath()).canonicalFilePath() == QFileInfo(currentModelPath_).canonicalFilePath())
        detail = "Modelo en uso actualmente.\n" + detail;
    details_->setText(detail);
    directoryLabel_->setText("Carpeta: " + directory_);
    const bool exists = selected && QFileInfo::exists(modelPath());
    modelsBox_->setEnabled(!running && selected); browse_->setEnabled(!running);
    backendBox_->setEnabled(!running && backendBox_->count() > 1);
    localModel_->setEnabled(!running && canActivate_);
    download_->setEnabled(!running && selected && !exists);
    activate_->setEnabled(!running && selected && exists && canActivate_);
    activate_->setToolTip(canActivate_ ? "Comprobar el archivo y reiniciar el motor C++." : "Disponible cuando termine la tarea del motor.");
    confirm_->setEnabled(!running && selected && exists && canActivate_);
    confirm_->setToolTip(canActivate_ ? "Activa el modelo seleccionado y guarda la elección." : "Disponible cuando termine la tarea del motor.");
    cancel_->setToolTip(running ? "Interrumpe la operación en curso." : "Vuelve a la conversación.");
    cancel_->setText(running ? "Cancelar" : "Cerrar");
}

void ModelDialog::cancelProcess() {
    if (process_.state() == QProcess::NotRunning) return;
    status_->setText("Cancelando…");
    process_.terminate();
    const auto pid = process_.processId();
    QTimer::singleShot(3000, this, [this, pid] {
        if (process_.state() != QProcess::NotRunning && process_.processId() == pid) process_.kill();
    });
}

void ModelDialog::reject() {
    if (process_.state() != QProcess::NotRunning) { closeWhenDone_ = true; cancelProcess(); return; }
    QDialog::reject();
}
