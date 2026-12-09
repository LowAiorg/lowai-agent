#pragma once

#include <QJsonArray>
#include <QJsonObject>
#include <QMap>
#include <QString>

// Version 1 JSON conversations, compatible with the MVP's individual files.
// The caller chooses an isolated directory and must enforce single-writer use.
class Conversations {
public:
    struct ImportSummary {
        int imported = 0;
        int skipped = 0;
        int invalid = 0;
    };
    explicit Conversations(QString directory);
    bool load(QString *error = nullptr);
    // Copies valid conversations from the MVP directory without modifying the
    // source. Existing identifiers are skipped, so repeating the import does
    // not duplicate or overwrite conversations.
    bool importMvp(const QString &sourceDirectory, ImportSummary *summary,
                   QString *error = nullptr);
    bool create(const QString &title, QString *error = nullptr);
    bool importPreview(const QJsonArray &messages, QString *error = nullptr);
    bool select(const QString &id);
    bool append(const QString &role, const QString &text, QString *error = nullptr);
    bool appendBlocks(const QString &role, const QString &text, const QJsonArray &blocks, QString *error = nullptr);
    bool setTitle(const QString &title, QString *error = nullptr);
    QList<QJsonObject> list() const;
    QJsonObject active() const;

private:
    bool save(const QJsonObject &item, QString *error);
    QString directory_;
    QMap<QString, QJsonObject> items_;
    QString activeId_;
};
