#include "chat.hpp"

#include <algorithm>
#include <cctype>
#include <ctime>
#include <cstring>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace ih {
namespace {

std::string metadata_string(const Metadata & metadata, const std::string & key) {
    const auto it = metadata.find(key);
    if (it == metadata.end() || !it->second.is_string()) {
        return std::string();
    }
    return it->second.string_value;
}

bool contains(const std::string & haystack, const char * needle) {
    return haystack.find(needle) != std::string::npos;
}

void append_message(std::string & out, const ChatMessage & message) {
    out += message.content;
}

}  // namespace

ChatFamily detect_chat_family(const Metadata & metadata) {
    const std::string tmpl = metadata_string(metadata, "tokenizer.chat_template");
    if (contains(tmpl, "<start_of_turn>")) {
        return ChatFamily::gemma3;
    }
    if (contains(tmpl, "<|start_of_role|>")) {
        return ChatFamily::granite;
    }
    if (contains(tmpl, "<|start_header_id|>") || contains(tmpl, "<|eot_id|>")) {
        return ChatFamily::llama3;
    }
    if (contains(tmpl, "<|im_start|>")) {
        return ChatFamily::chatml;
    }
    if (contains(tmpl, "<|assistant|>") && contains(tmpl, "<|user|>")) {
        return ChatFamily::olmo;
    }
    throw std::runtime_error(
        "unsupported chat template: no known format marker in tokenizer.chat_template");
}

const char * chat_family_name(ChatFamily family) {
    switch (family) {
        case ChatFamily::chatml: return "chatml";
        case ChatFamily::llama3: return "llama3";
        case ChatFamily::granite: return "granite";
        case ChatFamily::olmo: return "olmo";
        case ChatFamily::gemma3: return "gemma3";
    }
    return "unknown";
}

std::string render_chat_prompt(const ChatFamily & family,
                               const std::vector<ChatMessage> & messages,
                               bool add_generation_prompt) {
    std::string out;
    std::string gemma3_system;
    bool gemma3_system_used = false;
    for (const auto & message : messages) {
        switch (family) {
            case ChatFamily::chatml:
                out += "<|im_start|>";
                out += message.role;
                out += "\n";
                append_message(out, message);
                out += "<|im_end|>\n";
                break;
            case ChatFamily::llama3:
                out += "<|start_header_id|>";
                out += message.role;
                out += "<|end_header_id|>\n\n";
                append_message(out, message);
                out += "<|eot_id|>";
                break;
            case ChatFamily::granite:
                out += "<|start_of_role|>";
                out += message.role;
                out += "<|end_of_role|>";
                append_message(out, message);
                out += "<|end_of_text|>\n";
                break;
            case ChatFamily::olmo:
                out += "<|";
                out += message.role;
                out += "|>\n";
                append_message(out, message);
                break;
            case ChatFamily::gemma3: {
                if (message.role == "system") {
                    gemma3_system = message.content;
                    continue;
                }
                const std::string role =
                    message.role == "assistant" ? "model" : message.role;
                out += "<start_of_turn>";
                out += role;
                out += "\n";
                if (!gemma3_system.empty() && !gemma3_system_used && role == "user") {
                    out += gemma3_system;
                    out += "\n\n";
                    gemma3_system_used = true;
                }
                append_message(out, message);
                out += "<end_of_turn>\n";
                break;
            }
        }
    }
    if (add_generation_prompt) {
        switch (family) {
            case ChatFamily::chatml: out += "<|im_start|>assistant\n"; break;
            case ChatFamily::llama3:
                out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
                break;
            case ChatFamily::granite: out += "<|start_of_role|>assistant<|end_of_role|>"; break;
            case ChatFamily::olmo: out += "<|assistant|>"; break;
            case ChatFamily::gemma3: out += "<start_of_turn>model\n"; break;
        }
    }
    return out;
}


namespace {

std::string trim_copy(const std::string & text) {
    size_t begin = 0;
    size_t end = text.size();
    while (begin < end && std::isspace(static_cast<unsigned char>(text[begin]))) ++begin;
    while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1]))) --end;
    return text.substr(begin, end - begin);
}

std::string current_date_string() {
    const std::time_t now = std::time(nullptr);
    std::tm local{};
    localtime_r(&now, &local);
    char buffer[32];
    std::strftime(buffer, sizeof(buffer), "%d %b %Y", &local);
    return buffer;
}

Json tool_arguments(const Json & call) {
    if (const Json * arguments = call.find("arguments")) {
        return *arguments;
    }
    if (const Json * parameters = call.find("parameters")) {
        return *parameters;
    }
    return Json::object();
}

std::string render_chatml_with_tools(const std::vector<ChatMessage> & messages, bool add_generation_prompt,
                                     const std::vector<Json> & tools) {
    std::string out = "<|im_start|>system\n";
    size_t index = 0;
    if (!messages.empty() && messages[0].role == "system") {
        out += messages[0].content;
        index = 1;
    } else {
        out += "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";
    }
    out += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
           "You are provided with function signatures within <tools></tools> XML tags:\n<tools>";
    for (const Json & tool : tools) {
        out += "\n";
        out += tool.dump_spaced();
    }
    out += "\n</tools>\n\nFor each function call, return a json object with function name and "
           "arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": "
           "<function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n";
    bool previous_was_tool = false;
    for (; index < messages.size(); ++index) {
        const ChatMessage & message = messages[index];
        if (message.role == "tool") {
            if (!previous_was_tool) {
                out += "<|im_start|>user";
            }
            out += "\n<tool_response>\n";
            out += message.content;
            out += "\n</tool_response>";
            const bool next_is_tool =
                index + 1 < messages.size() && messages[index + 1].role == "tool";
            if (!next_is_tool) {
                out += "<|im_end|>\n";
            }
            previous_was_tool = true;
            continue;
        }
        previous_was_tool = false;
        if (message.role == "assistant" && !message.tool_calls.empty()) {
            out += "<|im_start|>assistant";
            if (!message.content.empty()) {
                out += "\n";
                out += message.content;
            }
            for (const ToolCall & call : message.tool_calls) {
                out += "\n<tool_call>\n{\"name\": \"";
                out += call.name;
                out += "\", \"arguments\": ";
                out += call.arguments.dump_spaced();
                out += "}\n</tool_call>";
            }
            out += "<|im_end|>\n";
            continue;
        }
        out += "<|im_start|>";
        out += message.role;
        out += "\n";
        out += message.content;
        out += "<|im_end|>\n";
    }
    if (add_generation_prompt) {
        out += "<|im_start|>assistant\n";
    }
    return out;
}

std::string render_llama3_with_tools(const std::vector<ChatMessage> & messages, bool add_generation_prompt,
                                     const std::vector<Json> & tools) {
    std::string out = "<|start_header_id|>system<|end_header_id|>\n\n";
    std::string system_message;
    size_t index = 0;
    if (!messages.empty() && messages[0].role == "system") {
        system_message = trim_copy(messages[0].content);
        index = 1;
    }
    out += "Environment: ipython\n";
    out += "Cutting Knowledge Date: December 2023\n";
    out += "Today Date: " + current_date_string() + "\n\n";
    out += system_message;
    out += "<|eot_id|>";

    std::string first_user;
    if (index < messages.size() && messages[index].role == "user") {
        first_user = trim_copy(messages[index].content);
        ++index;
    }
    out += "<|start_header_id|>user<|end_header_id|>\n\n";
    out += "Given the following functions, please respond with a JSON for a function call ";
    out += "with its proper arguments that best answers the given prompt.\n\n";
    out += "Respond in the format {\"name\": function name, \"parameters\": dictionary of "
           "argument name and its value}.";
    out += "Do not use variables.\n\n";
    for (const Json & tool : tools) {
        out += tool.dump(4);
        out += "\n\n";
    }
    out += first_user + "<|eot_id|>";

    for (; index < messages.size(); ++index) {
        const ChatMessage & message = messages[index];
        if (message.role == "tool") {
            out += "<|start_header_id|>ipython<|end_header_id|>\n\n";
            out += message.content;
            out += "<|eot_id|>";
            continue;
        }
        if (message.role == "assistant" && !message.tool_calls.empty()) {
            if (message.tool_calls.size() != 1) {
                throw std::runtime_error("llama3 chat templates support one tool call per turn");
            }
            const ToolCall & call = message.tool_calls.front();
            out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
            out += "{\"name\": \"";
            out += call.name;
            out += "\", \"parameters\": ";
            out += call.arguments.dump_spaced();
            out += "}<|eot_id|>";
            continue;
        }
        out += "<|start_header_id|>";
        out += message.role;
        out += "<|end_header_id|>\n\n";
        out += trim_copy(message.content);
        out += "<|eot_id|>";
    }
    if (add_generation_prompt) {
        out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
    }
    return out;
}

}  // namespace

std::string render_chat_prompt(const ChatFamily & family,
                               const std::vector<ChatMessage> & messages,
                               bool add_generation_prompt,
                               const std::vector<Json> & tools) {
    if (tools.empty()) {
        return render_chat_prompt(family, messages, add_generation_prompt);
    }
    switch (family) {
        case ChatFamily::chatml:
            return render_chatml_with_tools(messages, add_generation_prompt, tools);
        case ChatFamily::llama3:
            return render_llama3_with_tools(messages, add_generation_prompt, tools);
        case ChatFamily::granite:
        case ChatFamily::olmo:
        case ChatFamily::gemma3:
            throw std::runtime_error(
                "tool calling is not implemented for this chat template yet");
    }
    return std::string();
}

std::vector<ToolCall> parse_tool_calls(const ChatFamily & family, const std::string & text,
                                       std::string & content) {
    std::vector<ToolCall> calls;
    content.clear();
    if (family == ChatFamily::chatml) {
        const std::string open_tag = "<tool_call>";
        const std::string close_tag = "</tool_call>";
        size_t cursor = 0;
        bool first = true;
        while (true) {
            const size_t open = text.find(open_tag, cursor);
            if (open == std::string::npos) {
                break;
            }
            if (first) {
                content = trim_copy(text.substr(0, open));
                first = false;
            }
            const size_t close = text.find(close_tag, open + open_tag.size());
            const size_t body_end = close == std::string::npos ? text.size() : close;
            const std::string body =
                trim_copy(text.substr(open + open_tag.size(), body_end - open - open_tag.size()));
            try {
                const Json call = Json::parse(body);
                ToolCall parsed;
                if (const Json * name = call.find("name")) {
                    parsed.name = name->is_string() ? name->get<std::string>() : name->dump(0);
                }
                parsed.arguments = tool_arguments(call);
                if (!parsed.name.empty()) {
                    calls.push_back(parsed);
                }
            } catch (const std::exception &) {
                // A malformed tool call is not a reason to abort the process;
                // leave it out and let the agent answer as text.
                if (first) {
                    content = trim_copy(text);
                    first = false;
                }
            }
            if (close == std::string::npos) {
                cursor = text.size();
                break;
            }
            cursor = close + close_tag.size();
        }
        if (first) {
            content = trim_copy(text);
        }
        return calls;
    }
    if (family == ChatFamily::llama3) {
        std::string body = text;
        const size_t python_tag = body.find("<|python_tag|>");
        if (python_tag != std::string::npos) {
            content = trim_copy(body.substr(0, python_tag));
            body = body.substr(python_tag + std::strlen("<|python_tag|>"));
        }
        const size_t brace = body.find('{');
        if (brace == std::string::npos) {
            if (content.empty()) {
                content = trim_copy(text);
            }
            return calls;
        }
        if (content.empty()) {
            content = trim_copy(body.substr(0, brace));
        }
        try {
            size_t position = brace;
            const Json call = Json::parse_prefix(body, position);
            ToolCall parsed;
            if (const Json * name = call.find("name")) {
                parsed.name = name->is_string() ? name->get<std::string>() : name->dump(0);
            }
            parsed.arguments = tool_arguments(call);
            if (!parsed.name.empty()) {
                calls.push_back(parsed);
            }
        } catch (const std::exception &) {
            if (content.empty()) {
                content = trim_copy(text);
            }
        }
        return calls;
    }
    content = trim_copy(text);
    return calls;
}

}  // namespace ih
