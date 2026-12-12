// M1 reference-logits helper for the intelHD engine.
//
// This program is not part of the engine runtime. It loads the same GGUF with
// llama.cpp on CPU, tokenizes the prompt with the reference tokenizer, decodes
// the prompt and a few greedy steps, and writes raw float32 logits for
// comparison with `ihengine run --logits-output`.
//
// Usage:
//   ref_logits MODEL PROMPT OUT_PREFIX [MAX_NEW_TOKENS] [CONTEXT]
//
// Outputs:
//   OUT_PREFIX.logits.bin : "_IHLOG1_" + int32 n_vocab + int32 n_rows + float32 rows
//   OUT_PREFIX.json       : prompt/generated token ids and row metadata
//
// Build (paths relative to the pinned llama.cpp checkout):
//   g++ -O2 -std=c++17 tools/ref_logits.cpp \
//     -I <repo>/include -I <repo>/ggml/include \
//     -L <build>/bin -Wl,-rpath,<build>/bin \
//     -lllama -lggml -lggml-base -o ref_logits

#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <cstring>

static int seq_q = 0;
static int seq_k = 0;
static int seq_an = 0;
static bool moe_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    if (ask) return true;
    if (std::strcmp(t->name, "ffn_inp-0") == 0 || std::strcmp(t->name, "ffn_moe_out-0") == 0) {
        if (t->type == GGML_TYPE_F32) {
            const int64_t n = t->ne[0] * t->ne[1];
            const char * path = std::strcmp(t->name, "ffn_inp-0") == 0
                                    ? "/tmp/opencode/llama-ffn_inp.f32"
                                    : "/tmp/opencode/llama-moe_out.f32";
            FILE * f = std::fopen(path, "wb");
            if (f) { std::fwrite(t->data, sizeof(float), n, f); std::fclose(f); }
        }
        return true;
    }
    if (std::strcmp(t->name, "inp_embd") == 0 && t->type == GGML_TYPE_F32) {
        const int64_t n = t->ne[0] * t->ne[1];
        FILE * f = std::fopen("/tmp/opencode/llama-embd.f32", "wb");
        if (f) { std::fwrite(t->data, sizeof(float), n, f); std::fclose(f); }
        return true;
    }
    if (std::strcmp(t->name, "attn_norm-0") == 0 && t->type == GGML_TYPE_F32) {
        char path[64]; std::snprintf(path, sizeof(path), "/tmp/opencode/llama-attn_norm-%d.f32", seq_an++);
        const int64_t n = t->ne[0] * t->ne[1];
        FILE * f = std::fopen(path, "wb"); if (f) { std::fwrite(t->data, sizeof(float), n, f); std::fclose(f); }
        return true;
    }
    if (std::strcmp(t->name, "Qcur-0") == 0 && t->type == GGML_TYPE_F32) {
        char path[64]; std::snprintf(path, sizeof(path), "/tmp/opencode/llama-qcur-%d.f32", seq_q++);
        const int64_t n = t->ne[0] * t->ne[1] * t->ne[2];
        FILE * f = std::fopen(path, "wb"); if (f) { std::fwrite(t->data, sizeof(float), n, f); std::fclose(f); }
        return true;
    }
    if (std::strcmp(t->name, "Kcur-0") == 0 && t->type == GGML_TYPE_F32) {
        char path[64]; std::snprintf(path, sizeof(path), "/tmp/opencode/llama-kcur-%d.f32", seq_k++);
        const int64_t n = t->ne[0] * t->ne[1] * t->ne[2];
        FILE * f = std::fopen(path, "wb"); if (f) { std::fwrite(t->data, sizeof(float), n, f); std::fclose(f); }
        return true;
    }
    if (std::strcmp(t->name, "Qcur_normed-0") == 0 || std::strcmp(t->name, "Kcur_normed-0") == 0 ||
        std::strcmp(t->name, "Qcur-0") == 0 || std::strcmp(t->name, "Kcur-0") == 0) {
        if (t->type == GGML_TYPE_F32) {
            const int64_t n = t->ne[0] * t->ne[1] * t->ne[2];
            const char * path = std::strcmp(t->name, "Qcur_normed-0") == 0 ? "/tmp/opencode/llama-qnorm.f32"
                             : std::strcmp(t->name, "Kcur_normed-0") == 0 ? "/tmp/opencode/llama-knorm.f32"
                             : std::strcmp(t->name, "Qcur-0") == 0 ? "/tmp/opencode/llama-qrope.f32"
                             : "/tmp/opencode/llama-krope.f32";
            FILE * f = std::fopen(path, "wb");
            if (f) { std::fwrite(t->data, sizeof(float), n, f); std::fclose(f); }
        }
        return true;
    }
    if (std::strcmp(t->name, "l_out-0") == 0) {
        if (t->type == GGML_TYPE_F32) {
            const int64_t n = t->ne[0] * t->ne[1];
            FILE * f = std::fopen("/tmp/opencode/llama-layer0.f32", "wb");
            if (f) { std::fwrite(t->data, sizeof(float), n, f); std::fclose(f); }
        }
        return true;
    }
    if (std::strncmp(t->name, "ffn_moe_topk", 12) != 0) return true;
    int layer = -1;
    std::sscanf(t->name, "ffn_moe_topk-%d", &layer);
    const int32_t * data = reinterpret_cast<const int32_t *>(t->data);
    std::fprintf(stderr, "MOE_TOP layer=%d ne0=%lld ne1=%lld ne2=%lld:", layer,
                 (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2]);
    const int64_t count = t->ne[0] * t->ne[1];
    for (int64_t i = 0; i < count; ++i) {
        std::fprintf(stderr, " %d", data[i]);
    }
    std::fprintf(stderr, "\n");
    return true;
}

static bool write_json_metadata(
        const std::string & path,
        const std::string & model,
        const std::string & prompt,
        const std::vector<llama_token> & prompt_tokens,
        const std::vector<llama_token> & generated,
        int n_vocab,
        int n_rows) {
    std::ofstream out(path);
    if (!out) {
        return false;
    }
    out << "{\n";
    out << "  \"helper\": \"ref_logits\",\n";
    out << "  \"model\": \"" << model << "\",\n";
    out << "  \"prompt\": \"";
    for (char c : prompt) {
        switch (c) {
            case '\\': out << "\\\\"; break;
            case '"': out << "\\\""; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default: out << c; break;
        }
    }
    out << "\",\n";
    out << "  \"n_vocab\": " << n_vocab << ",\n";
    out << "  \"n_rows\": " << n_rows << ",\n";
    out << "  \"prompt_token_ids\": [";
    for (size_t i = 0; i < prompt_tokens.size(); ++i) {
        out << (i ? ", " : "") << prompt_tokens[i];
    }
    out << "],\n";
    out << "  \"generated_token_ids\": [";
    for (size_t i = 0; i < generated.size(); ++i) {
        out << (i ? ", " : "") << generated[i];
    }
    out << "]\n";
    out << "}\n";
    return static_cast<bool>(out);
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s MODEL PROMPT OUT_PREFIX [MAX_NEW_TOKENS] [CONTEXT]\n", argv[0]);
        return 2;
    }
    const std::string model_path = argv[1];
    const std::string prompt = argv[2];
    const std::string out_prefix = argv[3];
    const int max_new = argc > 4 ? std::atoi(argv[4]) : 4;
    const int context = argc > 5 ? std::atoi(argv[5]) : 512;
    if (max_new < 0 || context <= 0) {
        std::fprintf(stderr, "invalid max_new_tokens/context\n");
        return 2;
    }

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (model == nullptr) {
        std::fprintf(stderr, "failed to load model %s\n", model_path.c_str());
        llama_backend_free();
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> prompt_tokens(prompt.size() + 8);
    int n_prompt = llama_tokenize(
            vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()),
            prompt_tokens.data(), static_cast<int32_t>(prompt_tokens.size()),
            true, true);
    if (n_prompt < 0) {
        prompt_tokens.resize(-n_prompt);
        n_prompt = llama_tokenize(
                vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()),
                prompt_tokens.data(), static_cast<int32_t>(prompt_tokens.size()),
                true, true);
    }
    if (n_prompt <= 0) {
        std::fprintf(stderr, "tokenization produced no tokens\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    prompt_tokens.resize(n_prompt);
    if (n_prompt + max_new > context) {
        std::fprintf(stderr, "prompt + max_new exceeds context\n");
        llama_model_free(model);
        llama_backend_free();
        return 2;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(context);
    cparams.n_batch = static_cast<uint32_t>(std::max(n_prompt, 1));
    cparams.n_ubatch = static_cast<uint32_t>(std::max(n_prompt, 1));
    cparams.n_threads = 4;
    cparams.n_threads_batch = 4;
    cparams.no_perf = false;
    cparams.cb_eval = moe_cb;
    cparams.cb_eval_user_data = nullptr;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        std::fprintf(stderr, "failed to create context\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    std::vector<std::vector<float>> rows;

    llama_batch batch = llama_batch_init(n_prompt, 0, 1);
    for (int i = 0; i < n_prompt; ++i) {
        batch.token[i] = prompt_tokens[i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = 1;
    }
    batch.n_tokens = n_prompt;
    if (llama_decode(ctx, batch) != 0) {
        std::fprintf(stderr, "prefill decode failed\n");
        llama_batch_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    for (int i = 0; i < n_prompt; ++i) {
        const float * logits = llama_get_logits_ith(ctx, i);
        if (logits == nullptr) {
            std::fprintf(stderr, "missing prefill logits at %d\n", i);
            llama_batch_free(batch);
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
        rows.emplace_back(logits, logits + n_vocab);
    }
    llama_batch_free(batch);

    std::vector<llama_token> generated;
    for (int step = 0; step < max_new; ++step) {
        const std::vector<float> & previous = rows.back();
        int best = 0;
        for (int i = 1; i < n_vocab; ++i) {
            if (previous[i] > previous[best]) {
                best = i;
            }
        }
        generated.push_back(best);

        llama_batch one = llama_batch_init(1, 0, 1);
        one.token[0] = best;
        one.pos[0] = n_prompt + step;
        one.n_seq_id[0] = 1;
        one.seq_id[0][0] = 0;
        one.logits[0] = 1;
        one.n_tokens = 1;
        if (llama_decode(ctx, one) != 0) {
            std::fprintf(stderr, "decode step %d failed\n", step);
            llama_batch_free(one);
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
        const float * logits = llama_get_logits_ith(ctx, 0);
        if (logits == nullptr) {
            std::fprintf(stderr, "missing decode logits at step %d\n", step);
            llama_batch_free(one);
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
        rows.emplace_back(logits, logits + n_vocab);
        llama_batch_free(one);
    }

    const std::string logits_path = out_prefix + ".logits.bin";
    const std::string json_path = out_prefix + ".json";
    std::ofstream out(logits_path, std::ios::binary);
    if (!out) {
        std::fprintf(stderr, "cannot open %s\n", logits_path.c_str());
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    const char magic[8] = {'_', 'I', 'H', 'L', 'O', 'G', '1', '_'};
    const int32_t vocab_count = n_vocab;
    const int32_t row_count = static_cast<int32_t>(rows.size());
    out.write(magic, 8);
    out.write(reinterpret_cast<const char *>(&vocab_count), sizeof(vocab_count));
    out.write(reinterpret_cast<const char *>(&row_count), sizeof(row_count));
    for (const auto & row : rows) {
        out.write(reinterpret_cast<const char *>(row.data()), row.size() * sizeof(float));
    }
    out.close();

    if (!write_json_metadata(json_path, model_path, prompt, prompt_tokens, generated, n_vocab, row_count)) {
        std::fprintf(stderr, "cannot write %s\n", json_path.c_str());
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    std::printf("wrote %s (%d rows x %d vocab) and %s\n", logits_path.c_str(), row_count, n_vocab, json_path.c_str());
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
