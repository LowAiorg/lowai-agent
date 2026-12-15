#include "message_content.h"

#include <QRegularExpression>

namespace MessageContent {
ModelReply splitModelReply(const QString &text) {
    const auto trimmed = text.trimmed();
    const QString opening = "<think>";
    const QString closing = "</think>";
    if (!trimmed.startsWith(opening)) return {text, {}};
    const auto end = trimmed.indexOf(closing, opening.size());
    if (end < 0) return {{}, trimmed.mid(opening.size()).trimmed()};
    return {trimmed.mid(end + closing.size()).trimmed(),
            trimmed.mid(opening.size(), end - opening.size()).trimmed()};
}

QJsonArray fromText(const QString &text) {
    QJsonArray blocks;
    // Code fences are presentation only: never execute or interpret their content.
    const QRegularExpression fence("(?m)^```([^\\n`]*)\\n([\\s\\S]*?)^```[ \\t]*(?:\\n|$)");
    auto matches = fence.globalMatch(text);
    qsizetype pos = 0;
    while (matches.hasNext()) {
        const auto match = matches.next();
        if (match.capturedStart() > pos)
            blocks.append(QJsonObject{{"type", "text"}, {"text", text.mid(pos, match.capturedStart() - pos)}});
        blocks.append(QJsonObject{{"type", "code"}, {"language", match.captured(1).trimmed().left(40)}, {"text", match.captured(2)}});
        pos = match.capturedEnd();
    }
    if (pos < text.size() || blocks.isEmpty()) blocks.append(QJsonObject{{"type", "text"}, {"text", text.mid(pos)}});
    return blocks;
}

QString asHtml(const QJsonArray &blocks) {
    QString html;
    for (const auto &value : blocks) {
        const auto block = value.toObject();
        const auto type = block.value("type").toString();
        if (type == "text") {
            html += "<p>" + block.value("text").toString().toHtmlEscaped().replace('\n', "<br>") + "</p>";
        } else if (type == "code") {
            const auto language = block.value("language").toString().toHtmlEscaped();
            const auto code = block.value("text").toString().toHtmlEscaped();
            html += "<p style='color:#b8abc9'>" + (language.isEmpty() ? QString("Código") : language) + "</p>";
            html += "<pre style='background-color:#14161a;color:#eae5f3;white-space:pre-wrap'>" + code + "</pre>";
        } else if (type == "image") {
            // Image data is displayed only as a locally registered resource.
            const auto id = block.value("id").toString();
            if (QRegularExpression("^[0-9a-f-]{36}$").match(id).hasMatch())
                html += "<p><img src='genesys-da-image:" + id + "' width='320'></p>";
        } else {
            html += "<p style='color:#aaa'>[Contenido no compatible con esta versión]</p>";
        }
    }
    return html;
}
}
