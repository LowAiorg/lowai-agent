#pragma once

#include <QJsonObject>
#include <QString>

namespace ToolProposal {
struct Action { bool valid = false; bool final = false; QString name; QJsonObject args; QString text; QString error; };
// Parses only one JSON object with an exact supported schema.
Action parse(const QString &response);
QString systemPrompt();
}
