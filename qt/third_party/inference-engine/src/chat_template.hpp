#pragma once

#include <string>
#include <vector>

#include "chat.hpp"
#include "gguf.hpp"

namespace ih {

// Renders tokenizer.chat_template from the GGUF. Known families keep the
// byte-validated hardcoded renderer; unknown templates go through a safe Jinja
// subset (for/if/elif/else/set, message fields, loop, trim/tojson/length and
// raise_exception). Unsupported constructs fail with an explicit error.
class ChatTemplate {
public:
    static ChatTemplate from_metadata(const Metadata & metadata,
                                      const std::string & bos_token = std::string(),
                                      const std::string & template_dir = std::string());

    std::string render(const std::vector<ChatMessage> & messages,
                       bool add_generation_prompt,
                       const std::vector<Json> & tools = {},
                       bool enable_thinking = true) const;

    bool known() const { return known_; }
    ChatFamily family() const { return family_; }
    std::string name() const;

private:
    bool known_ = false;
    ChatFamily family_ = ChatFamily::chatml;
    std::string source_;
    std::string bos_token_;
    std::string template_dir_;
    bool source_mentions_tools_ = false;
};

}  // namespace ih
