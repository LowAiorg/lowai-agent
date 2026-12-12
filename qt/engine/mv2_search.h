#pragma once

#include <QJsonArray>
#include <QJsonObject>
#include <QString>
#include <QVector>

// A conversation recovered from the confirmed frames of an MV2 memory.
struct Mv2Conversation {
    QString id;
    QString title;
    QString firstMessage;
    QString text;
    QJsonArray history;
    QJsonObject memory;
    QJsonObject forgotten;
};

struct Mv2Match {
    int index = -1;
    double score = 0.0;
    QString snippet;
};

// Reads only user/assistant text from conversation_segments frames. Other
// segments and tool/reasoning blocks are ignored.
QVector<Mv2Conversation> extractMv2Conversations(const QJsonObject &report);

// Local relevance ranking with term frequency and inverse document frequency.
// Ranking is lexical, not a neural embedding, and never leaves the device.
QVector<Mv2Match> searchMv2Conversations(const QVector<Mv2Conversation> &conversations,
                                         const QString &query, int limit = 10);
