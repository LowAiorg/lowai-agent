#pragma once

#include <QFile>
#include <QJsonArray>

QString readMv2Frames(QFile &file, quint64 tocOffset, quint64 tocLength, quint64 payloadStart,
                      qint64 *exportedBytes, QJsonArray *frames);
