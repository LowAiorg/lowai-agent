#pragma once

#include <QJsonObject>
#include <QString>
#include "agent_tools.h"

namespace ToolProposal {
struct Action { bool valid = false; bool final = false; QString name; QJsonObject args; QString text; QString error; };
// Parses only one JSON object with an exact supported schema.
Action parse(const QString &response);
// Resolves explicit, low-risk file commands without invoking the model. This
// keeps the agent responsive on small CPUs where grammar-constrained planning
// is the slowest part of a turn.
Action fastRoute(const QString &request);
QString systemPrompt();
QString systemPrompt(const AgentTools::Permissions &permissions);
}
