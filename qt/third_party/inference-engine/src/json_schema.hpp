#pragma once

#include <string>

#include "json.hpp"

namespace ih {

// Prefix-constrained JSON Schema validator used by grammar-constrained
// decoding. It supports the subset that covers tool arguments and structured
// output:
//   type (string or array), const, enum (strings and completed values),
//   properties, required, additionalProperties (bool or schema),
//   items, minItems, maxItems, minLength, maxLength, minimum, maximum,
//   anyOf and oneOf.
//
// `accepts` returns true when the text is a valid prefix or a completed
// document. `complete` parses the exact document and validates it.
class JsonSchemaGrammar {
public:
    explicit JsonSchemaGrammar(Json schema);

    bool accepts(const std::string & text) const;
    bool complete(const std::string & text) const;
    const Json & schema() const { return schema_; }

private:
    Json schema_;
};

}  // namespace ih
