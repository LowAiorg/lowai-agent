#pragma once

#include <QJsonObject>
#include <QList>
#include <QString>
#include <functional>

namespace AgentTools {
struct Permissions {
    bool files = true;    // list, read, search, outline, file_info
    bool create = true;   // create new files only (compatible with previous tool mode)
    bool edit = false;    // overwrite or edit existing files
    bool remove = false;  // delete files
    bool shell = false;   // shell.run, project.tests, run_build
    bool git = false;     // git read and write operations
    bool network = false; // web.fetch, web.download, web.search
    bool mcp = false;     // configured MCP server tools/resources/prompts
    bool host = false;    // local CPU/memory/disk/network/date/system sensors
    bool sandbox = false; // isolated Python via bubblewrap
    bool todo = true;     // persistent local todo list
    bool allows(const QString &permission) const;
    QString summary() const;
};

struct Context {
    QString workspace;
    QString stateDirectory;
    QString mcpServer;
    QString mcpToken;
    int mcpTimeoutSeconds = 30;
    Permissions permissions;
    std::function<bool()> cancelled;
};

struct ToolSpec {
    QString name;
    QString description;
    QString permission;
    bool confirm = true;
    QJsonObject parameters;
};

struct Result {
    bool ok = false;
    QString title;
    QString text;
};

QList<ToolSpec> allSpecs();
QList<ToolSpec> enabledSpecs(const Permissions &permissions);
bool findSpec(const QString &name, ToolSpec *spec = nullptr);
bool permissionEnabled(const QString &name, const Permissions &permissions);
QJsonObject planSchema(const Permissions &permissions);
QString systemPrompt(const Permissions &permissions);
bool validateArguments(const QString &name, const QJsonObject &args, QString *error);
QString preview(const QString &name, const QJsonObject &args, const Context &context);
Result execute(const QString &name, const QJsonObject &args, const Context &context);
}
