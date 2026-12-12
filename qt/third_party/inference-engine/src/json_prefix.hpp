#pragma once

#include <cstddef>
#include <string>

namespace ih {

// Incremental JSON prefix validation used to constrain tool-call decoding.
//
// Returns true when `text` can still become a valid JSON document (prefix) or
// is already one. `complete` reports whether a full value ends inside `text`,
// and `value_end` receives the offset right after that value (trailing
// whitespace or extra bytes are ignored).
bool json_prefix_status(const std::string & text, bool & complete, size_t & value_end);

}  // namespace ih
