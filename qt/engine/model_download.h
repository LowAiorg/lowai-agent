#pragma once

#include <QByteArray>
#include <QString>

namespace ModelDownload {
bool validPayload(const QByteArray &magic, const QByteArray &digestHex, const QString &expectedSha);
}
