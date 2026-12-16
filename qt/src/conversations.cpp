#include "conversations.h"

#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonDocument>
#include <QSaveFile>
#include <QUuid>
#include <algorithm>

namespace {
QString now() { return QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs); }
QString uuid() { return QUuid::createUuid().toString(QUuid::WithoutBraces); }
bool validId(const QString &id) {
    const QUuid value(id);
    return !value.isNull() && value.toString(QUuid::WithoutBraces) == id;
}
void setError(QString *error, const QString &text) { if (error) *error = text; }

const char *const kMemoryFields[] = {"name", "cat", "dog", "trip", "likes"};

QJsonObject sanitizeMemory(const QJsonObject &input) {
    QJsonObject memory;
    for (const char *field : kMemoryFields) {
        const auto entry = input.value(field).toObject();
        const auto value = entry.value("value").toString().trimmed().left(200);
        const auto updated = entry.value("updated").toString().trimmed().left(64);
        if (value.isEmpty()) continue;
        memory.insert(field, QJsonObject{{"value", value}, {"updated", updated}});
    }
    return memory;
}

QJsonObject sanitizeForget(const QJsonObject &input) {
    QJsonObject forgotten;
    for (const char *field : kMemoryFields) {
        const auto value = input.value(field);
        const auto stamp = value.isObject()
                               ? value.toObject().value("updated").toString().trimmed().left(64)
                               : value.toString().trimmed().left(64);
        if (!stamp.isEmpty()) forgotten.insert(field, stamp);
    }
    return forgotten;
}
}

Conversations::Conversations(QString directory) : directory_(std::move(directory)) {}

bool Conversations::load(QString *error) {
    if (!QDir().mkpath(directory_)) {
        setError(error, "No se pudo crear el directorio de conversaciones.");
        return false;
    }
    if (!QFile::setPermissions(directory_, QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner)) {
        setError(error, "No se pudieron proteger las conversaciones.");
        return false;
    }
    QMap<QString, QJsonObject> loaded;
    const QDir dir(directory_);
    for (const auto &name : dir.entryList({"*.json"}, QDir::Files | QDir::NoSymLinks, QDir::Name)) {
        QFile file(dir.filePath(name));
        if (!file.open(QIODevice::ReadOnly)) {
            setError(error, "No se pudo leer " + name + ": " + file.errorString());
            return false;
        }
        const auto doc = QJsonDocument::fromJson(file.readAll());
        if (!doc.isObject()) continue;
        auto item = doc.object();
        const auto id = item.value("id").toString();
        const auto messages = item.value("messages");
        if (item.value("version").toInt() != 1 || !validId(id) || name != id + ".json" || !messages.isArray()) continue;
        bool valid = true;
        for (const auto &message : messages.toArray()) if (!message.isObject()) { valid = false; break; }
        if (!valid) continue;
        if (!item.value("title").isString()) item.insert("title", "Nueva conversación");
        if (!item.value("created").isString()) item.insert("created", now());
        if (!item.value("updated").isString()) item.insert("updated", item.value("created"));
        const auto memory = sanitizeMemory(item.value("memory").toObject());
        const auto forgotten = sanitizeForget(item.value("memory_forget").toObject());
        if (memory.isEmpty()) item.remove("memory"); else item.insert("memory", memory);
        if (forgotten.isEmpty()) item.remove("memory_forget"); else item.insert("memory_forget", forgotten);
        loaded.insert(id, item);
    }
    items_ = loaded;
    activeId_.clear();
    const auto sorted = list();
    if (!sorted.isEmpty()) activeId_ = sorted.first().value("id").toString();
    return true;
}

bool Conversations::importMvp(const QString &sourceDirectory, ImportSummary *summary,
                              QString *error) {
    if (!summary) { setError(error, "Falta el resumen de importación."); return false; }
    *summary = ImportSummary{};
    const auto source = QDir::cleanPath(QFileInfo(sourceDirectory).absoluteFilePath());
    const auto destination = QDir::cleanPath(QFileInfo(directory_).absoluteFilePath());
    if (source == destination) {
        setError(error, "La carpeta de origen y la de la vista previa son la misma.");
        return false;
    }
    const QFileInfo sourceInfo(source);
    if (!sourceInfo.exists() || !sourceInfo.isDir()) {
        setError(error, "No existe la carpeta de conversaciones del MVP.");
        return false;
    }
    constexpr qint64 maxFile = 16 * 1024 * 1024;
    constexpr int maxFiles = 2000;
    constexpr const char *roles[] = {"user", "assistant", "tool", "error"};
    QDir dir(source);
    const auto files = dir.entryInfoList({"*.json"}, QDir::Files | QDir::NoSymLinks, QDir::Name);
    if (files.size() > maxFiles) {
        setError(error, "La carpeta del MVP contiene demasiados archivos para importar.");
        return false;
    }
    for (const auto &info : files) {
        if (info.size() > maxFile) { ++summary->invalid; continue; }
        QFile file(info.absoluteFilePath());
        if (!file.open(QIODevice::ReadOnly)) {
            setError(error, "No se pudo leer " + info.fileName() + ": " + file.errorString());
            return false;
        }
        const auto doc = QJsonDocument::fromJson(file.readAll());
        if (!doc.isObject()) { ++summary->invalid; continue; }
        auto item = doc.object();
        const auto id = item.value("id").toString();
        const auto messages = item.value("messages");
        if (item.value("version").toInt() != 1 || !validId(id) ||
            info.fileName() != id + ".json" || !messages.isArray()) {
            ++summary->invalid;
            continue;
        }
        bool valid = true;
        for (const auto &value : messages.toArray()) {
            if (!value.isObject()) { valid = false; break; }
            const auto message = value.toObject();
            bool knownRole = false;
            for (const char *role : roles)
                if (message.value("role").toString() == QLatin1String(role)) knownRole = true;
            if (!knownRole || !message.value("text").isString()) { valid = false; break; }
        }
        if (!valid) { ++summary->invalid; continue; }
        // No sobrescribir ni una conversación cargada ni un archivo previo,
        // aunque el archivo previo sea inválido y load() lo haya ignorado.
        if (items_.contains(id) || QFileInfo::exists(QDir(directory_).filePath(id + ".json"))) {
            ++summary->skipped;
            continue;
        }
        if (!item.value("title").isString()) item.insert("title", "Importada del MVP");
        if (!item.value("created").isString()) item.insert("created", now());
        if (!item.value("updated").isString()) item.insert("updated", item.value("created"));
        if (!save(item, error)) return false;
        items_.insert(id, item);
        ++summary->imported;
    }
    if (activeId_.isEmpty() && !items_.isEmpty())
        activeId_ = list().first().value("id").toString();
    return true;
}

bool Conversations::save(const QJsonObject &item, QString *error) {
    const auto id = item.value("id").toString();
    if (!validId(id)) { setError(error, "Identificador de conversación no válido."); return false; }
    QSaveFile file(QDir(directory_).filePath(id + ".json"));
    // Do not fall back to direct writes: a failed save must not truncate history.
    file.setDirectWriteFallback(false);
    if (!file.open(QIODevice::WriteOnly)) { setError(error, file.errorString()); return false; }
    if (!file.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner)) {
        setError(error, "No se pudieron proteger los permisos del archivo.");
        file.cancelWriting();
        return false;
    }
    const auto data = QJsonDocument(item).toJson(QJsonDocument::Compact) + '\n';
    if (file.write(data) != data.size()) { setError(error, file.errorString()); file.cancelWriting(); return false; }
    if (!file.commit()) { setError(error, file.errorString()); return false; }
    return true;
}

bool Conversations::create(const QString &title, QString *error) {
    const auto id = uuid();
    const auto timestamp = now();
    QJsonObject item{{"version", 1}, {"id", id}, {"title", title.trimmed().isEmpty() ? "Nueva conversación" : title.trimmed()},
                     {"created", timestamp}, {"updated", timestamp}, {"messages", QJsonArray()}};
    if (!save(item, error)) return false;
    items_.insert(id, item); activeId_ = id;
    return true;
}

bool Conversations::importPreview(const QJsonArray &messages, QString *error, const QString &title) {
    QJsonArray converted;
    for (const auto &value : messages) {
        if (!value.isObject()) { setError(error, "Historial de vista previa no válido."); return false; }
        auto message = value.toObject();
        const auto role = message.value("role").toString();
        if ((role != "user" && role != "assistant" && role != "tool" && role != "error") || !message.value("text").isString()) {
            setError(error, "Historial de vista previa no válido."); return false;
        }
        if (!message.value("id").isString()) message.insert("id", uuid());
        if (!message.value("timestamp").isString()) message.insert("timestamp", now());
        converted.append(message);
    }
    const auto id = uuid();
    const auto timestamp = now();
    QJsonObject item{{"version", 1}, {"id", id}, {"title", title},
                     {"created", timestamp}, {"updated", timestamp}, {"messages", converted}};
    if (!save(item, error)) return false;
    items_.insert(id, item); activeId_ = id;
    return true;
}

bool Conversations::select(const QString &id) {
    if (!items_.contains(id)) return false;
    activeId_ = id;
    return true;
}

bool Conversations::append(const QString &role, const QString &text, QString *error) {
    return appendBlocks(role, text, {}, error);
}

bool Conversations::appendBlocks(const QString &role, const QString &text, const QJsonArray &blocks, QString *error) {
    if (!items_.contains(activeId_) || (role != "user" && role != "assistant" && role != "tool" && role != "error")) {
        setError(error, "Conversación o tipo de mensaje no válido."); return false;
    }
    auto item = items_.value(activeId_);
    auto messages = item.value("messages").toArray();
    const auto timestamp = now();
    QJsonObject message{{"id", uuid()}, {"role", role}, {"text", text}, {"timestamp", timestamp}};
    if (!blocks.isEmpty()) message.insert("blocks", blocks);
    messages.append(message);
    item.insert("messages", messages); item.insert("updated", timestamp);
    if (!save(item, error)) return false;
    items_.insert(activeId_, item);
    return true;
}

bool Conversations::setTitle(const QString &title, QString *error) {
    if (!items_.contains(activeId_) || title.simplified().isEmpty()) {
        setError(error, "Título o conversación no válido."); return false;
    }
    auto item = items_.value(activeId_);
    item.insert("title", title.simplified().left(80));
    if (!save(item, error)) return false;
    items_.insert(activeId_, item);
    return true;
}

bool Conversations::clearActive(QString *error) {
    if (!items_.contains(activeId_)) {
        setError(error, "No hay una conversación activa.");
        return false;
    }
    auto item = items_.value(activeId_);
    item.insert("messages", QJsonArray());
    item.insert("updated", now());
    if (!save(item, error)) return false;
    items_.insert(activeId_, item);
    return true;
}

QJsonObject Conversations::memory() const {
    return items_.value(activeId_).value("memory").toObject();
}

QJsonObject Conversations::memoryForget() const {
    return items_.value(activeId_).value("memory_forget").toObject();
}

QJsonObject Conversations::fusedMemory() const {
    QJsonObject fused;
    for (auto item = items_.cbegin(); item != items_.cend(); ++item) {
        const auto memory = sanitizeMemory(item.value().value("memory").toObject());
        const auto forgotten = sanitizeForget(item.value().value("memory_forget").toObject());
        for (const char *field : kMemoryFields) {
            const auto entry = memory.value(field).toObject();
            const auto value = entry.value("value").toString();
            const auto updated = entry.value("updated").toString();
            if (value.isEmpty()) continue;
            const auto tombstone = forgotten.value(field).toString();
            if (!tombstone.isEmpty() && (updated.isEmpty() || updated <= tombstone)) continue;
            const auto current = fused.value(field).toObject();
            if (!current.isEmpty() && current.value("updated").toString() >= updated) continue;
            fused.insert(field, QJsonObject{{"value", value}, {"updated", updated}});
        }
    }
    return fused;
}

bool Conversations::setMemory(const QJsonObject &memory, QString *error) {
    return setMemoryState(memory, items_.value(activeId_).value("memory_forget").toObject(),
                          error);
}

bool Conversations::setMemoryState(const QJsonObject &memory, const QJsonObject &forgotten,
                                   QString *error) {
    if (!items_.contains(activeId_)) {
        setError(error, "No hay una conversación activa para guardar memoria.");
        return false;
    }
    auto item = items_.value(activeId_);
    const auto clean = sanitizeMemory(memory);
    const auto forget = sanitizeForget(forgotten);
    if (clean.isEmpty()) item.remove("memory"); else item.insert("memory", clean);
    if (forget.isEmpty()) item.remove("memory_forget"); else item.insert("memory_forget", forget);
    if (!save(item, error)) return false;
    items_.insert(activeId_, item);
    return true;
}

bool Conversations::forgetMemory(const QStringList &fields, QString *error) {
    if (!items_.contains(activeId_)) {
        setError(error, "No hay una conversación activa para olvidar.");
        return false;
    }
    auto item = items_.value(activeId_);
    auto memory = sanitizeMemory(item.value("memory").toObject());
    auto forgotten = sanitizeForget(item.value("memory_forget").toObject());
    const auto timestamp = now();
    for (const auto &field : fields) {
        bool known = false;
        for (const char *candidate : kMemoryFields) known = known || field == QLatin1String(candidate);
        if (!known) continue;
        memory.remove(field);
        forgotten.insert(field, timestamp);
    }
    if (memory.isEmpty()) item.remove("memory"); else item.insert("memory", memory);
    if (forgotten.isEmpty()) item.remove("memory_forget"); else item.insert("memory_forget", forgotten);
    if (!save(item, error)) return false;
    items_.insert(activeId_, item);
    return true;
}

QList<QJsonObject> Conversations::list() const {
    auto result = items_.values();
    std::sort(result.begin(), result.end(), [](const auto &a, const auto &b) {
        const auto left = a.value("updated").toString();
        const auto right = b.value("updated").toString();
        return left == right ? a.value("id").toString() < b.value("id").toString() : left > right;
    });
    return result;
}

QJsonObject Conversations::active() const { return items_.value(activeId_); }
