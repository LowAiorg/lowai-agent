// Dump the exact tool-aware chat prompt produced by llama.cpp's Jinja renderer.
//
//   ./chat_tools_ref MODEL.gguf OUT.bin
//
// Uses common_chat_templates_apply with the same tool set as ihengine agent's
// builtins, so the engine renderer can be compared byte-for-byte.
#include "chat.h"
#include "llama.h"

#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s MODEL.gguf OUT.bin\n", argv[0]);
        return 2;
    }
    llama_backend_init();
    llama_model_params params = llama_model_default_params();
    params.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], params);
    if (!model) {
        std::fprintf(stderr, "cannot load model\n");
        return 1;
    }
    common_chat_templates_ptr tmpls = common_chat_templates_init(model, "");
    common_chat_templates_inputs inputs;
    inputs.use_jinja = true;
    inputs.add_generation_prompt = true;
    inputs.messages.push_back(common_chat_msg{"system", "You are a helpful assistant.", {}});
    inputs.messages.push_back(
        common_chat_msg{"user", "List the files in the directory and tell me how many there are.", {}});
    inputs.tools.push_back(common_chat_tool{
        "list_dir", "List file names in a directory inside the workspace.",
        R"({"type":"object","properties":{"path":{"type":"string","description":"Directory path relative to the workspace"}},"required":[]})"});
    inputs.tools.push_back(common_chat_tool{
        "read_file", "Read a UTF-8 text file inside the workspace (first 8 KiB).",
        R"({"type":"object","properties":{"path":{"type":"string","description":"File path relative to the workspace"}},"required":["path"]})"});
    const common_chat_params rendered = common_chat_templates_apply(tmpls.get(), inputs);
    const std::string prompt = rendered.prompt.str();
    FILE * out = std::fopen(argv[2], "wb");
    if (!out) {
        std::fprintf(stderr, "cannot open output\n");
        return 1;
    }
    std::fwrite(prompt.data(), 1, prompt.size(), out);
    std::fclose(out);
    std::printf("bytes %zu\n", prompt.size());
    for (unsigned char c : prompt) {
        if (c == '\n') std::printf("\\n");
        else if (c == '\t') std::printf("\\t");
        else if (c < 32 || c >= 127) std::printf("\\x%02x", c);
        else std::putchar(c);
    }
    std::printf("\n");
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
