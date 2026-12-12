#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "gguf.hpp"
#include "json.hpp"
#include "sampler.hpp"

namespace ih {

// Chat prompt formats supported by the engine. Detection uses the markers in
// the model's tokenizer.chat_template so the family follows the GGUF metadata
// instead of a hardcoded model list.
enum class ChatFamily { chatml, llama3, granite, olmo, gemma3 };

struct ToolCall {
    std::string name;
    Json arguments;
};

struct ChatMessage {
    std::string role;  // system | user | assistant | tool
    std::string content;
    std::vector<ToolCall> tool_calls;
};

ChatFamily detect_chat_family(const Metadata & metadata);
const char * chat_family_name(ChatFamily family);

// Renders the conversation exactly like llama.cpp's llama_chat_apply_template
// for the same family (validated byte-for-byte by tools/chat_prompt_ref.cpp).
std::string render_chat_prompt(const ChatFamily & family,
                               const std::vector<ChatMessage> & messages,
                               bool add_generation_prompt);

// Renders the same conversation with OpenAI-style tool definitions.
std::string render_chat_prompt(const ChatFamily & family,
                               const std::vector<ChatMessage> & messages,
                               bool add_generation_prompt,
                               const std::vector<Json> & tools);

// Extracts tool calls from generated text; `content` receives the text that is
// not part of a tool call. Returns an empty vector when the reply is plain text.
std::vector<ToolCall> parse_tool_calls(const ChatFamily & family, const std::string & text,
                                       std::string & content);

}  // namespace ih
