#pragma once

#include <QString>

struct KnowledgeResult { bool ok; QString context; QString error; };
// Read-only compatibility with the MVP's JSONL index and deletion tombstones.
KnowledgeResult retrieveKnowledge(const QString &directory, const QString &query);
KnowledgeResult retrieveKnowledgeSources(const QString &legacyDir, const QString &indexDir, const QString &query);
