#include "model_download.h"
#include "catalog.h"

#include <QCommandLineParser>
#include <QCoreApplication>
#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonDocument>
#include <QNetworkAccessManager>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QTemporaryFile>
#include <QTextStream>
#include <QTimer>
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>
#include <cstring>
#include <memory>
#include <csignal>

namespace {
void printError(const QString &message) { QTextStream(stderr) << message << Qt::endl; }
constexpr qint64 maxDownload = 64ll * 1024 * 1024 * 1024;
volatile std::sig_atomic_t cancelRequested = 0;
void requestCancel(int) { cancelRequested = 1; }
bool verifyExisting(const QString &path, const QString &expected, QString *error) {
    if (QFileInfo(path).isSymLink()) { *error = "El modelo no puede ser un enlace simbólico."; return false; }
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly) || file.size() > maxDownload) { *error = "No se puede leer el archivo de modelo."; return false; }
    QCryptographicHash digest(QCryptographicHash::Sha256);
    QByteArray magic;
    while (!file.atEnd()) {
        const auto chunk = file.read(256 * 1024);
        if (chunk.isEmpty() && file.error() != QFileDevice::NoError) { *error = "No se pudo leer el modelo completo."; return false; }
        if (magic.size() < 4) magic.append(chunk.left(4 - magic.size()));
        digest.addData(chunk);
    }
    if (!ModelDownload::validPayload(magic, digest.result().toHex(), expected)) {
        *error = "El archivo no supera la comprobación GGUF y SHA-256."; return false;
    }
    return true;
}
}

int main(int argc, char **argv) {
    QCoreApplication app(argc, argv);
    QCoreApplication::setApplicationName("genesys-da-model-download");
    QCommandLineParser parser;
    parser.setApplicationDescription("Consulta el catálogo y descarga explícitamente un modelo GGUF.");
    parser.addHelpOption();
    QCommandLineOption list("list", "Mostrar catálogo JSON.");
    QCommandLineOption id("id", "Identificador del modelo del catálogo.", "modelo");
    QCommandLineOption directory("directory", "Directorio de destino existente.", "carpeta");
    QCommandLineOption verify("verify", "Verificar sin modificar un modelo ya descargado.");
    parser.addOption(list); parser.addOption(id); parser.addOption(directory); parser.addOption(verify);
    parser.process(app);
    QString error;
    if (parser.isSet(list)) {
        const auto entries = ModelCatalog::entries(&error);
        if (!error.isEmpty()) { printError(error); return 1; }
        QTextStream(stdout) << QJsonDocument(entries).toJson(QJsonDocument::Compact) << Qt::endl;
        return 0;
    }
    if (!parser.isSet(id) || !parser.isSet(directory)) {
        printError("Indica --list o --id MODELO --directory CARPETA."); return 2;
    }
    const auto model = ModelCatalog::find(parser.value(id), &error);
    if (!error.isEmpty()) { printError(error); return 1; }
    const QDir targetDir(parser.value(directory));
    if (!targetDir.exists()) { printError("El directorio de destino no existe."); return 1; }
    const auto target = targetDir.absoluteFilePath(model.value("id").toString() + ".gguf");
    if (parser.isSet(verify)) {
        if (!verifyExisting(target, model.value("sha256").toString(), &error)) { printError(error); return 1; }
        QTextStream(stdout) << "Modelo verificado: " << target << Qt::endl;
        return 0;
    }
    if (QFile::exists(target)) { printError("El archivo de destino ya existe; no se sobrescribirá."); return 1; }
    QTemporaryFile temporary(targetDir.absoluteFilePath(".genesys-da-download-XXXXXX"));
    if (!temporary.open() || !temporary.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner)) {
        printError("No se pudo crear un temporal privado en el destino."); return 1;
    }
    QNetworkAccessManager network;
    QNetworkRequest request{QUrl(model.value("url").toString())};
    request.setAttribute(QNetworkRequest::RedirectPolicyAttribute, QNetworkRequest::NoLessSafeRedirectPolicy);
    request.setTransferTimeout(60000);
    request.setRawHeader("Accept-Encoding", "identity");
    auto *reply = network.get(request);
    QCryptographicHash digest(QCryptographicHash::Sha256);
    QByteArray magic;
    qint64 total = 0;
    QString failure;
    std::signal(SIGTERM, requestCancel);
    std::signal(SIGINT, requestCancel);
    QTimer cancellation;
    cancellation.setInterval(100);
    QObject::connect(&cancellation, &QTimer::timeout, &app, [&] {
        if (cancelRequested && failure.isEmpty()) { failure = "Descarga cancelada."; reply->abort(); }
    });
    cancellation.start();
    auto consume = [&] {
        while (reply->bytesAvailable() > 0 && failure.isEmpty()) {
            if (cancelRequested) { failure = "Descarga cancelada."; reply->abort(); break; }
            const auto chunk = reply->read(256 * 1024);
            if (chunk.isEmpty()) break;
            if (total > maxDownload - chunk.size()) { failure = "La descarga supera el límite permitido."; reply->abort(); break; }
            if (magic.size() < 4) magic.append(chunk.left(4 - magic.size()));
            digest.addData(chunk);
            if (temporary.write(chunk) != chunk.size()) { failure = "No se pudo guardar la descarga: " + temporary.errorString(); reply->abort(); break; }
            total += chunk.size();
        }
    };
    QObject::connect(reply, &QNetworkReply::readyRead, &app, consume);
    QObject::connect(reply, &QNetworkReply::downloadProgress, &app, [](qint64 received, qint64 totalBytes) {
        if (totalBytes > 0) QTextStream(stderr) << "\rDescargando: " << (received * 100 / totalBytes) << "%" << Qt::flush;
    });
    QObject::connect(reply, &QNetworkReply::finished, &app, [&] {
        consume();
        if (cancelRequested && failure.isEmpty()) failure = "Descarga cancelada.";
        if (failure.isEmpty() && reply->error() != QNetworkReply::NoError) failure = reply->errorString();
        if (failure.isEmpty() && reply->url().scheme() != "https") failure = "La descarga terminó fuera de HTTPS.";
        const auto length = reply->header(QNetworkRequest::ContentLengthHeader);
        if (failure.isEmpty() && length.isValid() && length.toLongLong() != total) failure = "La longitud descargada no coincide.";
        if (failure.isEmpty() && !ModelDownload::validPayload(magic, digest.result().toHex(), model.value("sha256").toString()))
            failure = "El archivo no supera la comprobación GGUF y SHA-256.";
        if (failure.isEmpty() && (!temporary.flush() || ::fsync(temporary.handle()) != 0)) failure = "No se pudo sincronizar el archivo temporal.";
        if (cancelRequested && failure.isEmpty()) failure = "Descarga cancelada.";
        if (failure.isEmpty() && ::link(QFile::encodeName(temporary.fileName()).constData(), QFile::encodeName(target).constData()) != 0)
            failure = "No se pudo publicar el modelo sin sobrescribir: " + QString::fromLocal8Bit(std::strerror(errno));
        if (!failure.isEmpty()) { printError("\nDescarga fallida: " + failure); app.exit(1); return; }
        const int dirFd = ::open(QFile::encodeName(targetDir.absolutePath()).constData(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (dirFd < 0 || ::fsync(dirFd) != 0) {
            if (dirFd >= 0) ::close(dirFd);
            printError("\nModelo publicado, pero no se pudo sincronizar el directorio."); app.exit(1); return;
        }
        ::close(dirFd);
        QTextStream(stdout) << "Modelo verificado: " << target << Qt::endl;
        app.exit(0);
    });
    return app.exec();
}
