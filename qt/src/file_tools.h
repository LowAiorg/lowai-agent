#pragma once

#include <QString>

namespace FileTools {
struct Result { bool ok; QString text; };
// Read-only operation scoped to a user-selected project root.
Result listDirectory(const QString &projectRoot, const QString &relative = ".");
Result readFile(const QString &projectRoot, const QString &relative);
// Creates a new file only; caller must request confirmation before calling.
Result createFile(const QString &projectRoot, const QString &relative, const QString &content);
}
