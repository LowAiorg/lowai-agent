#pragma once

#include <QJsonObject>
#include <QString>

// Read-only structural, footer BLAKE3 and manifest SHA-256 checks; this does
// not decode frames, recover WAL or verify the decoded TOC's own checksum.
QJsonObject inspectMv2Memory(const QString &directory);
