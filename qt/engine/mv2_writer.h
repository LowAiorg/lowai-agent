#pragma once

#include <QJsonArray>
#include <QJsonObject>
#include <QString>

// Creates a committed MV2 segment at a new path. Input uses the export frame schema.
QString writeMv2Segment(const QString &path, const QJsonArray &frames);

// Recreates committed frames and their segment manifest in a new memory directory.
QString recreateMv2Memory(const QString &path, const QJsonObject &exported);
