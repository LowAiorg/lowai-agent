#pragma once

#include <QJsonArray>
#include <QJsonObject>
#include <QString>

namespace ModelCatalog {
QJsonArray entries(QString *error);
QJsonObject find(const QString &id, QString *error);
}
