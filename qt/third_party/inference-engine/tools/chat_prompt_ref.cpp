// Dump the exact chat prompt produced by llama.cpp's template renderer.
//
//   ./chat_prompt_ref MODEL.gguf OUT.bin
//
// Writes the rendered prompt for a fixed four-message conversation, so the
// engine's own renderer can be compared byte-for-byte.
#include "llama.h"

#include <cstdio>
#include <cstring>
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
        std::fprintf(stderr, "cannot load %s\n", argv[1]);
        return 1;
    }
    const char * tmpl = llama_model_chat_template(model, nullptr);
    if (!tmpl) {
        std::fprintf(stderr, "model has no chat template\n");
        return 1;
    }
    const llama_chat_message messages[] = {
        {"system", "You are a helpful assistant."},
        {"user", "Hola, quien eres?"},
        {"assistant", "Soy un asistente local."},
        {"user", "Resume en una frase."},
    };
    std::vector<char> buffer(1 << 20);
    const int32_t size = llama_chat_apply_template(tmpl, messages, 4, true, buffer.data(),
                                                   static_cast<int32_t>(buffer.size()));
    if (size < 0) {
        std::fprintf(stderr, "llama_chat_apply_template failed (%d)\n", size);
        return 1;
    }
    FILE * out = std::fopen(argv[2], "wb");
    if (!out) {
        std::fprintf(stderr, "cannot open %s\n", argv[2]);
        return 1;
    }
    std::fwrite(buffer.data(), 1, static_cast<size_t>(size), out);
    std::fclose(out);
    std::printf("bytes %d\n", size);
    for (int i = 0; i < size; ++i) {
        const unsigned char c = static_cast<unsigned char>(buffer[static_cast<size_t>(i)]);
        if (c == '\n') std::printf("\\n");
        else if (c == '\r') std::printf("\\r");
        else if (c == '\t') std::printf("\\t");
        else if (c < 32 || c >= 127) std::printf("\\x%02x", c);
        else std::putchar(c);
    }
    std::printf("\n");
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
