#pragma once

#include <QJsonArray>
#include <QJsonObject>
#include <QString>

namespace MessageContent {
// Blocks remain extensible JSON. Unknown block types must be retained by storage.
QJsonArray fromText(const QString &text);
struct ModelReply { QString answer; QString thinking; };
ModelReply splitModelReply(const QString &text);
QString asHtml(const QJsonArray &blocks);
}
