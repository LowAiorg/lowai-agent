#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "json.hpp"

namespace ih {

struct ToolSchema {
    std::string name;
    Json parameters;  // JSON-schema object: {"type":"object","properties":{...},"required":[...]}
};

// Validates a tool-call JSON prefix against the tool schemas.
//
// While the prefix is a JSON string that is the tool name, only bytes that can
// still become one of `tools` names are accepted. While inside the arguments
// object, keys must belong to the tool's schema and values must match the
// declared JSON type. Returns false when the prefix cannot be completed into a
// valid call.
bool tool_prefix_status(const std::string & prefix, const std::vector<ToolSchema> & tools,
                        bool & complete, size_t & value_end);

}  // namespace ih
