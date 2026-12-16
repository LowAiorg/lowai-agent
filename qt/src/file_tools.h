#pragma once

#include <QString>

namespace FileTools {
struct Result { bool ok; QString text; };
// Read-only operation scoped to a user-selected project root.
Result listDirectory(const QString &projectRoot, const QString &relative = ".");
Result readFile(const QString &projectRoot, const QString &relative);
// Creates a new file only; caller must request confirmation before calling.
Result createFile(const QString &projectRoot, const QString &relative, const QString &content);
// Writes/overwrites a text file atomically inside the project after confirmation.
Result writeFile(const QString &projectRoot, const QString &relative, const QString &content);
// Replaces an exact unique substring in a text file after confirmation.
Result editFile(const QString &projectRoot, const QString &relative,
                const QString &oldText, const QString &newText);
// Deletes one regular file inside the project after confirmation.
Result deleteFile(const QString &projectRoot, const QString &relative);
// Reads a bounded text file for internal tools without adding display headers.
Result readText(const QString &projectRoot, const QString &relative, QString *content,
                bool *truncated = nullptr);
}
