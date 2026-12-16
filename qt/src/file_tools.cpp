#include "file_tools.h"

#include <QDir>
#include <QDirIterator>
#include <QFileInfo>
#include <QFile>
#include <QStringDecoder>
#include <QUuid>
#include <fcntl.h>
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <cstring>

namespace {
constexpr qsizetype maxBytes = 256 * 1024;
struct Fd {
    int value = -1;
    explicit Fd(int fd = -1) : value(fd) {}
    ~Fd() { if (value >= 0) ::close(value); }
    Fd(const Fd &) = delete;
    Fd &operator=(const Fd &) = delete;
};
bool sensitive(const QString &name) {
    static const QStringList names{".env", ".netrc", ".pgpass", "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519", "credentials.json", "secrets.json", "secrets.yaml", "secrets.yml", "config.json", ".git", ".ssh", ".gnupg", ".aws", ".kube", ".docker"};
    static const QStringList suffixes{".pem", ".key", ".p12", ".pfx", ".keystore", ".jks"};
    const auto lower = name.toLower();
    if (names.contains(lower) || lower.startsWith(".env.")) return true;
    for (const auto &suffix : suffixes) if (lower.endsWith(suffix)) return true;
    return false;
}
// Open every directory relative to an already-open descriptor. O_NOFOLLOW
// prevents a symlink substitution between validation and opening.
int openParent(const QString &root, const QString &relative, QByteArray *name) {
    if (relative.isEmpty() || relative.contains(QChar('\0')) || QDir::isAbsolutePath(relative)) { errno = EINVAL; return -1; }
    const auto parts = relative.split('/');
    for (const auto &part : parts) {
        if (part.isEmpty() || part == "." || part == ".." || sensitive(part)) { errno = EINVAL; return -1; }
    }
    if (root.contains(QChar('\0'))) { errno = EINVAL; return -1; }
    int fd = ::open(QFile::encodeName(root).constData(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) return -1;
    for (qsizetype i = 0; i + 1 < parts.size(); ++i) {
        const auto part = QFile::encodeName(parts[i]);
        const int next = ::openat(fd, part.constData(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
        const int saved = errno;
        ::close(fd);
        if (next < 0) { errno = saved; return -1; }
        fd = next;
    }
    *name = QFile::encodeName(parts.last());
    return fd;
}
QString errorText() { return QString::fromLocal8Bit(std::strerror(errno)); }

bool writeAll(int fd, const QByteArray &data, QString *error) {
    qsizetype written = 0;
    while (written < data.size()) {
        const auto count = ::write(fd, data.constData() + written, size_t(data.size() - written));
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) {
            if (error) *error = errorText();
            return false;
        }
        written += count;
    }
    return true;
}

FileTools::Result atomicReplace(const QString &projectRoot, const QString &relative,
                     const QByteArray &data, bool overwrite) {
    if (data.size() > maxBytes) return {false, "El contenido supera el límite de 256 KiB."};
    QByteArray name;
    Fd parent(openParent(projectRoot, relative, &name));
    if (parent.value < 0) return {false, "No se puede acceder a la ruta del proyecto: " + errorText()};
    struct stat existing {};
    const int status = ::fstatat(parent.value, name.constData(), &existing, AT_SYMLINK_NOFOLLOW);
    if (status == 0) {
        if (S_ISLNK(existing.st_mode)) return {false, "No se siguen enlaces simbólicos."};
        if (!S_ISREG(existing.st_mode)) return {false, "La ruta no es un archivo normal."};
        if (!overwrite) return {false, "El archivo ya existe; no se sobrescribe."};
    } else if (errno != ENOENT) {
        return {false, "No se puede comprobar el archivo: " + errorText()};
    }
    const auto temp = QByteArray(".genesys-da-") + QUuid::createUuid().toByteArray(QUuid::WithoutBraces);
    Fd file(::openat(parent.value, temp.constData(), O_WRONLY | O_CLOEXEC | O_CREAT | O_EXCL | O_NOFOLLOW, 0600));
    if (file.value < 0) return {false, "No se pudo preparar el archivo: " + errorText()};
    QString writeError;
    if (!writeAll(file.value, data, &writeError)) {
        ::unlinkat(parent.value, temp.constData(), 0);
        return {false, "No se pudo escribir: " + writeError};
    }
    if (::fsync(file.value) != 0) {
        const auto error = errorText();
        ::unlinkat(parent.value, temp.constData(), 0);
        return {false, "No se pudo sincronizar: " + error};
    }
    const int target = ::openat(parent.value, name.constData(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (target >= 0) {
        struct stat st {};
        const bool regular = ::fstat(target, &st) == 0 && S_ISREG(st.st_mode);
        ::close(target);
        if (!regular) {
            ::unlinkat(parent.value, temp.constData(), 0);
            return {false, "La ruta no es un archivo normal."};
        }
    }
    if (::renameat(parent.value, temp.constData(), parent.value, name.constData()) != 0) {
        const auto error = errorText();
        ::unlinkat(parent.value, temp.constData(), 0);
        return {false, "No se pudo guardar el archivo: " + error};
    }
    if (::fsync(parent.value) != 0) return {false, "Archivo guardado, pero no se pudo sincronizar el directorio."};
    return {true, QString()};
}
}

namespace FileTools {
Result listDirectory(const QString &projectRoot, const QString &relative) {
    int directory = -1;
    if (relative == ".") {
        if (projectRoot.contains(QChar('\0'))) return {false, "Ruta de proyecto no válida."};
        directory = ::open(QFile::encodeName(projectRoot).constData(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    } else {
        QByteArray name;
        Fd parent(openParent(projectRoot, relative, &name));
        if (parent.value >= 0) directory = ::openat(parent.value, name.constData(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    }
    if (directory < 0) return {false, "La carpeta no existe o no se puede abrir dentro del proyecto."};
    DIR *stream = ::fdopendir(directory);
    if (!stream) { ::close(directory); return {false, "La carpeta no se puede leer."}; }
    QStringList lines;
    bool truncated = false;
    errno = 0;
    while (const auto *entry = ::readdir(stream)) {
        const QByteArray name(entry->d_name);
        if (name.startsWith('.')) continue;
        struct stat status {};
        if (::fstatat(directory, name.constData(), &status, AT_SYMLINK_NOFOLLOW) != 0 || S_ISLNK(status.st_mode)) { errno = 0; continue; }
        if (lines.size() >= 200) { truncated = true; break; }
        auto display = QFile::decodeName(name);
        display.replace('\n', "\\n"); display.replace('\r', "\\r");
        lines.append((S_ISDIR(status.st_mode) ? "📁 " : "📄 ") + display.left(250));
        errno = 0;
    }
    const int readError = errno;
    ::closedir(stream);
    if (readError != 0 && !truncated) return {false, "No se pudo leer la carpeta."};
    lines.sort(Qt::CaseInsensitive);
    if (lines.isEmpty()) lines.append("La carpeta está vacía o solo contiene elementos ocultos o enlaces.");
    if (truncated) lines.append("Resultados limitados a 200 elementos.");
    return {true, "Contenido de " + (relative == "." ? QString("la carpeta seleccionada") : relative) + ":\n" + lines.join('\n')};
}

Result readFile(const QString &projectRoot, const QString &relative) {
    QByteArray name;
    Fd parent(openParent(projectRoot, relative, &name));
    if (parent.value < 0) return {false, "No se puede acceder a la ruta del proyecto: " + errorText()};
    Fd file(::openat(parent.value, name.constData(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
    if (file.value < 0) return {false, "No se puede abrir el archivo: " + errorText()};
    struct stat status {};
    if (::fstat(file.value, &status) != 0 || !S_ISREG(status.st_mode)) return {false, "Solo se pueden leer archivos normales."};
    QByteArray bytes;
    char buffer[8192];
    while (bytes.size() <= maxBytes) {
        const auto count = ::read(file.value, buffer, qMin(qsizetype(sizeof(buffer)), maxBytes + 1 - bytes.size()));
        if (count < 0 && errno == EINTR) continue;
        if (count < 0) return {false, "No se pudo leer el archivo: " + errorText()};
        if (count == 0) break;
        bytes.append(buffer, count);
    }
    bool truncated = bytes.size() > maxBytes;
    if (truncated) bytes.truncate(maxBytes);
    if (bytes.contains('\0')) return {false, "El archivo parece binario y no se mostrará."};
    QStringDecoder decoder(QStringDecoder::Utf8);
    QString text = decoder.decode(bytes);
    if (decoder.hasError()) return {false, "El archivo no es texto UTF-8 válido."};
    auto lines = text.split('\n');
    if (lines.size() > 400) { lines = lines.mid(0, 400); truncated = true; }
    return {true, "Archivo: " + relative + "\n\n" + lines.join('\n') + (truncated ? "\n\n[Contenido truncado]" : "")};
}

Result createFile(const QString &projectRoot, const QString &relative, const QString &content) {
    const auto data = content.toUtf8();
    if (data.size() > maxBytes) return {false, "El contenido supera el límite de 256 KiB."};
    QByteArray name;
    Fd parent(openParent(projectRoot, relative, &name));
    if (parent.value < 0) return {false, "No se puede acceder a la ruta del proyecto: " + errorText()};
    const auto temp = QByteArray(".genesys-da-") + QUuid::createUuid().toByteArray(QUuid::WithoutBraces);
    Fd file(::openat(parent.value, temp.constData(), O_WRONLY | O_CLOEXEC | O_CREAT | O_EXCL | O_NOFOLLOW, 0600));
    if (file.value < 0) return {false, "No se pudo preparar el archivo: " + errorText()};
    qsizetype written = 0;
    while (written < data.size()) {
        const auto count = ::write(file.value, data.constData() + written, data.size() - written);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) { const auto error = errorText(); ::unlinkat(parent.value, temp.constData(), 0); return {false, "No se pudo escribir: " + error}; }
        written += count;
    }
    if (::fsync(file.value) != 0) { const auto error = errorText(); ::unlinkat(parent.value, temp.constData(), 0); return {false, "No se pudo sincronizar: " + error}; }
    if (::linkat(parent.value, temp.constData(), parent.value, name.constData(), 0) != 0) {
        const auto error = errorText(); ::unlinkat(parent.value, temp.constData(), 0);
        return {false, "No se pudo crear el archivo; no se sobrescriben archivos existentes: " + error};
    }
    if (::unlinkat(parent.value, temp.constData(), 0) != 0) return {false, "Archivo creado, pero no se pudo retirar el temporal."};
    if (::fsync(parent.value) != 0) return {false, "Archivo creado, pero no se pudo sincronizar el directorio."};
    return {true, "Archivo creado: " + relative};
}

Result writeFile(const QString &projectRoot, const QString &relative, const QString &content) {
    const auto data = content.toUtf8();
    const auto replaced = atomicReplace(projectRoot, relative, data, true);
    if (!replaced.ok) return replaced;
    return {true, "Archivo escrito: " + relative + "\nBytes: " + QString::number(data.size())};
}

Result readText(const QString &projectRoot, const QString &relative, QString *content, bool *truncated) {
    QByteArray name;
    Fd parent(openParent(projectRoot, relative, &name));
    if (parent.value < 0) return {false, "No se puede acceder a la ruta del proyecto: " + errorText()};
    Fd file(::openat(parent.value, name.constData(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
    if (file.value < 0) return {false, "No se puede abrir el archivo: " + errorText()};
    struct stat status {};
    if (::fstat(file.value, &status) != 0 || !S_ISREG(status.st_mode)) return {false, "Solo se pueden leer archivos normales."};
    QByteArray bytes;
    char buffer[8192];
    while (bytes.size() <= maxBytes) {
        const auto count = ::read(file.value, buffer, qMin(qsizetype(sizeof(buffer)), maxBytes + 1 - bytes.size()));
        if (count < 0 && errno == EINTR) continue;
        if (count < 0) return {false, "No se pudo leer el archivo: " + errorText()};
        if (count == 0) break;
        bytes.append(buffer, count);
    }
    const bool clipped = bytes.size() > maxBytes;
    if (clipped) bytes.truncate(maxBytes);
    if (bytes.contains('\0')) return {false, "El archivo parece binario y no se mostrará."};
    QStringDecoder decoder(QStringDecoder::Utf8);
    QString text = decoder.decode(bytes);
    if (decoder.hasError()) return {false, "El archivo no es texto UTF-8 válido."};
    if (content) *content = text;
    if (truncated) *truncated = clipped;
    return {true, QString()};
}

Result editFile(const QString &projectRoot, const QString &relative,
                const QString &oldText, const QString &newText) {
    if (oldText.isEmpty()) return {false, "Falta el texto a reemplazar."};
    QString text;
    bool truncated = false;
    const auto read = readText(projectRoot, relative, &text, &truncated);
    if (!read.ok) return read;
    if (truncated) return {false, "El archivo supera el límite de 256 KiB para editar."};
    const int count = text.count(oldText);
    if (count != 1) {
        return {false, QString("El texto aparece %1 veces; debe aparecer exactamente una vez.").arg(count)};
    }
    text.replace(oldText, newText);
    const auto replaced = atomicReplace(projectRoot, relative, text.toUtf8(), true);
    if (!replaced.ok) return replaced;
    return {true, "Archivo editado: " + relative + "\nReemplazos: 1"};
}

Result deleteFile(const QString &projectRoot, const QString &relative) {
    QByteArray name;
    Fd parent(openParent(projectRoot, relative, &name));
    if (parent.value < 0) return {false, "No se puede acceder a la ruta del proyecto: " + errorText()};
    struct stat status {};
    if (::fstatat(parent.value, name.constData(), &status, AT_SYMLINK_NOFOLLOW) != 0) {
        return {false, "No se pudo comprobar el archivo: " + errorText()};
    }
    if (S_ISLNK(status.st_mode)) return {false, "No se eliminan enlaces simbólicos."};
    if (!S_ISREG(status.st_mode)) return {false, "Solo se pueden eliminar archivos normales."};
    if (::unlinkat(parent.value, name.constData(), 0) != 0) {
        return {false, "No se pudo eliminar el archivo: " + errorText()};
    }
    return {true, "Archivo eliminado: " + relative + "\nBytes: " + QString::number(qint64(status.st_size))};
}
}
