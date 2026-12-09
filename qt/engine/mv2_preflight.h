#pragma once

#include <QJsonObject>
#include <QString>

// Read-only structural and integrity checks, including WAL record hashes.
// Optionally exports supported committed frames. Does not replay WAL.
QJsonObject inspectMv2Memory(const QString &directory, bool exportFrames = false);
