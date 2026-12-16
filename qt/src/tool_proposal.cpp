#include "tool_proposal.h"

#include "agent_tools.h"

#include <QDir>
#include <QJsonDocument>
#include <QRegularExpression>
#include <QSet>

namespace ToolProposal {
Action parse(const QString &response) {
    Action result;
    if (response.toUtf8().size() > 270 * 1024) { result.error = "Respuesta del planificador demasiado grande."; return result; }
    QJsonParseError error;
    const auto doc = QJsonDocument::fromJson(response.trimmed().toUtf8(), &error);
    if (error.error != QJsonParseError::NoError || !doc.isObject()) { result.error = "El planificador no devolvió un objeto JSON válido."; return result; }
    const auto obj = doc.object();
    if (obj.size() == 1 && obj.value("final").isString() && !obj.value("final").toString().trimmed().isEmpty()) {
        result.valid = result.final = true; result.text = obj.value("final").toString(); return result;
    }
    if (obj.size() != 2 || !obj.value("tool").isString() || !obj.value("args").isObject()) {
        result.error = "La propuesta debe contener solo tool y args."; return result;
    }
    const auto name = obj.value("tool").toString();
    const auto args = obj.value("args").toObject();
    QString validationError;
    if (!AgentTools::validateArguments(name, args, &validationError)) {
        result.error = validationError.isEmpty() ? "Los argumentos de la herramienta no son válidos." : validationError;
        return result;
    }
    result.valid = true; result.name = name; result.args = args;
    return result;
}

namespace {
QString cleanPath(QString path) {
    path = path.trimmed();
    while (path.size() >= 2 && ((path.startsWith('"') && path.endsWith('"')) ||
                                (path.startsWith('\'') && path.endsWith('\''))))
        path = path.mid(1, path.size() - 2).trimmed();
    while (!path.isEmpty() && QStringLiteral(".,;:").contains(path.back())) path.chop(1);
    if (path.isEmpty() || path.size() > 4096 || path.contains(QChar('\0')) ||
        QDir::isAbsolutePath(path) || path.split('/').contains("..") || path == ".")
        return {};
    return path;
}

bool validPath(const QString &path) {
    return !path.isEmpty() && path.size() <= 4096 && !path.contains(QChar('\0')) &&
           !QDir::isAbsolutePath(path) && !path.split('/').contains("..") && path != ".";
}
}

Action fastRoute(const QString &request) {
    Action result;
    const auto text = request.simplified();
    if (text.isEmpty()) return result;

    static const QRegularExpression create(
        R"((?:crea|crear|escribe|escribir|genera|generar)\s+(?:un\s+|el\s+)?(?:archivo\s+|documento\s+)?([^\s,;]+)\s+(?:con|que\s+contenga|conteniendo|:)\s*(.+))",
        QRegularExpression::CaseInsensitiveOption);
    const auto created = create.match(text);
    if (created.hasMatch()) {
        auto path = cleanPath(created.captured(1));
        auto content = created.captured(2).trimmed();
        if (content.startsWith("el texto ", Qt::CaseInsensitive)) content = content.mid(9);
        if (!path.isEmpty() && !content.isEmpty() && content.toUtf8().size() <= 256 * 1024) {
            result.valid = true;
            result.name = "fs.create";
            result.args = QJsonObject{{"path", path}, {"content", content}};
            return result;
        }
    }

    static const QRegularExpression read(
        R"((?:lee|leer|abre|abrir|muestra|muéstrame|enséñame)\s+(?:el\s+)?(?:contenido\s+(?:de|del)\s+)?(?:archivo\s+)?([^\s,;]+))",
        QRegularExpression::CaseInsensitiveOption);
    const auto readMatch = read.match(text);
    if (readMatch.hasMatch()) {
        const auto path = cleanPath(readMatch.captured(1));
        if (validPath(path)) {
            result.valid = true;
            result.name = "fs.read";
            result.args = QJsonObject{{"path", path}};
            return result;
        }
    }

    static const QRegularExpression list(
        R"((?:(?:lista|listar|ls|muestra|muéstrame|enséñame|ver)\b.*\b(?:archivos?|carpetas?|directorio|proyecto|contenido)|(?:qué|que)\s+(?:archivos?|hay)\b))",
        QRegularExpression::CaseInsensitiveOption);
    if (list.match(text).hasMatch()) {
        result.valid = true;
        result.name = "fs.list";
        result.args = QJsonObject{{"path", "."}};
        return result;
    }
    return result;
}

QString systemPrompt() {
    return AgentTools::systemPrompt(AgentTools::Permissions{});
}

QString systemPrompt(const AgentTools::Permissions &permissions) {
    return AgentTools::systemPrompt(permissions);
}
}
