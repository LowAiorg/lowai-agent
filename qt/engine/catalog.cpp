#include "catalog.h"
#include "catalog_data.h"

#include <QJsonDocument>
#include <QRegularExpression>
#include <QSet>
#include <QUrl>

namespace ModelCatalog {
QJsonArray entries(QString *error) {
    if (error) error->clear();
    QJsonParseError parse;
    const auto doc = QJsonDocument::fromJson(QByteArray(genesys_da_catalog_json), &parse);
    if (parse.error != QJsonParseError::NoError || !doc.isArray()) { if (error) *error = "Catálogo de modelos no válido."; return {}; }
    QSet<QString> ids;
    const QRegularExpression idPattern("^[a-z0-9][a-z0-9.-]{0,80}$");
    const QRegularExpression shaPattern("^[0-9a-f]{64}$");
    for (const auto &value : doc.array()) {
        const auto item = value.toObject();
        const auto id = item.value("id").toString();
        const auto url = QUrl(item.value("url").toString());
        if (!value.isObject() || !idPattern.match(id).hasMatch() || ids.contains(id) ||
            !item.value("name").isString() || !shaPattern.match(item.value("sha256").toString()).hasMatch() ||
            !url.isValid() || url.scheme() != "https" || url.host().isEmpty() || item.value("size_mb").toInt() <= 0) {
            if (error) *error = "El catálogo contiene una entrada inválida.";
            return {};
        }
        ids.insert(id);
    }
    return doc.array();
}
QJsonObject find(const QString &id, QString *error) {
    const auto values = entries(error);
    if (error && !error->isEmpty()) return {};
    for (const auto &value : values) if (value.toObject().value("id").toString() == id) return value.toObject();
    if (error) *error = "El modelo no figura en el catálogo.";
    return {};
}
}
