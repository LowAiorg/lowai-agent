#pragma once

#include <QString>

struct IndexResult { bool ok; QString text; };
// Indexes into a dedicated C++ index directory; never modifies existing MVP indexes.
IndexResult indexProject(const QString &project, const QString &indexDir);
IndexResult indexFile(const QString &path, const QString &indexDir);
