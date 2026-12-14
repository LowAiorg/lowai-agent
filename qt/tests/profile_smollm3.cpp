// Optional GNU ld probe for the Linux x86-64 SmolLM3-3B benchmark only.
// Relink the chat executable with this object and --wrap for both matmul
// symbols. Each request runs serially. Never log inputs or activations.
#include "weights.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace {
using Clock = std::chrono::steady_clock;
struct Sample {
    int64_t calls = 0, gate_up = 0, down = 0, qkvo = 0, batch = 0;
};
thread_local Sample sample;

[[noreturn]] void unsupported() {
    std::fputs("La sonda requiere SmolLM3-3B y una proyección final por pasada.\n", stderr);
    std::exit(EXIT_FAILURE);
}
} // namespace

// cpu.cpp calls the vector overload (including output resize) for the layers.
// Inside weights.cpp that overload binds directly to the member function.
extern "C" void __real__ZN2ih6matmulERKNS_9CpuMatrixERKSt6vectorIfSaIfEElRS5_(
    const ih::CpuMatrix &, const std::vector<float> &, int64_t, std::vector<float> &);

extern "C" void __wrap__ZN2ih6matmulERKNS_9CpuMatrixERKSt6vectorIfSaIfEElRS5_(
    const ih::CpuMatrix &matrix, const std::vector<float> &input, int64_t tokens,
    std::vector<float> &output) {
    if (!sample.calls) sample.batch = tokens;
    if (sample.batch != tokens) unsupported();
    ++sample.calls;
    const auto start = Clock::now();
    __real__ZN2ih6matmulERKNS_9CpuMatrixERKSt6vectorIfSaIfEElRS5_(matrix, input, tokens, output);
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();

    if (matrix.rows == 11008 && matrix.cols == 2048) sample.gate_up += ns;
    else if (matrix.rows == 2048 && matrix.cols == 11008) sample.down += ns;
    else if ((matrix.rows == 512 || matrix.rows == 2048) && matrix.cols == 2048) sample.qkvo += ns;
    else unsupported();
}

// cpu.cpp calls the raw pointer overload for the final vocabulary projection.
extern "C" void __real__ZNK2ih9CpuMatrix6matmulEPKflPf(
    const ih::CpuMatrix *, const float *, int64_t, float *);

extern "C" void __wrap__ZNK2ih9CpuMatrix6matmulEPKflPf(
    const ih::CpuMatrix *matrix, const float *input, int64_t tokens, float *output) {
    if (matrix->rows != 128256 || matrix->cols != 2048 || sample.calls != 36 * 7 || tokens != 1)
        unsupported();
    const auto start = Clock::now();
    __real__ZNK2ih9CpuMatrix6matmulEPKflPf(matrix, input, tokens, output);
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    std::fprintf(stderr,
                 "{\"batch\":%ld,\"calls\":%ld,\"gate_up_ns\":%ld,\"down_ns\":%ld,"
                 "\"qkvo_ns\":%ld,\"vocab_ns\":%ld}\n",
                 sample.batch, sample.calls + 1, sample.gate_up, sample.down, sample.qkvo, ns);
    sample = {};
}
