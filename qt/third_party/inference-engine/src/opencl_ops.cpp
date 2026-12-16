#include "opencl_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <numeric>
#include <string>
#include <vector>

#include "cpu.hpp"
#include "dequant.hpp"
#include "errors.hpp"
#include "gguf.hpp"
#include "kv_cache.hpp"
#include "opencl_kernel_source.hpp"
#include "opencl_runtime.hpp"
#include "sha256.hpp"
#include "smollm3_layout.hpp"
#include "util.hpp"
#include "weights.hpp"

namespace ih {
namespace {

struct OperatorResult {
    std::string name;
    std::string shape;
    double max_abs = 0.0;
    double mean_abs = 0.0;
    double tolerance = 0.0;
    bool passed = false;
    double wall_seconds = 0.0;
    double device_seconds = 0.0;
    std::optional<std::string> tensor_name;
    std::optional<std::string> tensor_type;
    std::optional<std::string> note;

    Json describe() const {
        Json out = Json::object();
        out["name"] = name;
        out["shape"] = shape;
        out["max_abs"] = max_abs;
        out["mean_abs"] = mean_abs;
        out["tolerance"] = tolerance;
        out["passed"] = passed;
        out["wall_seconds"] = wall_seconds;
        out["device_seconds"] = device_seconds;
        if (tensor_name) out["tensor_name"] = *tensor_name;
        if (tensor_type) out["tensor_type"] = *tensor_type;
        if (note) out["note"] = *note;
        return out;
    }
};

struct Comparison {
    double max_abs = 0.0;
    double mean_abs = 0.0;
    bool all_finite = true;
};

Comparison compare(const std::vector<float> & actual, const std::vector<float> & expected) {
    if (actual.size() != expected.size()) {
        throw Error("operator output size mismatch", ExitCode::failure, "opencl_check");
    }
    Comparison result;
    for (size_t index = 0; index < actual.size(); ++index) {
        if (!std::isfinite(actual[index]) || !std::isfinite(expected[index])) {
            result.all_finite = false;
        }
        const double difference =
            std::fabs(static_cast<double>(actual[index]) - static_cast<double>(expected[index]));
        result.max_abs = std::max(result.max_abs, difference);
        result.mean_abs += difference;
    }
    result.mean_abs /= static_cast<double>(actual.size());
    return result;
}

std::vector<float> random_vector(size_t size, uint64_t seed) {
    std::vector<float> values(size);
    uint64_t state = seed;
    for (size_t index = 0; index < size; ++index) {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        values[index] = static_cast<float>((static_cast<int64_t>(state >> 33) % 2001) - 1000) /
                        500.0f;
    }
    return values;
}

void apply_rope_reference(std::vector<float> & values, int64_t tokens, int64_t heads,
                          int64_t head_dim, int64_t n_rot, int64_t start_position,
                          double freq_base) {
    const int64_t pairs = n_rot / 2;
    for (int64_t token = 0; token < tokens; ++token) {
        const double absolute = static_cast<double>(start_position + token);
        for (int64_t head = 0; head < heads; ++head) {
            float * head_values = values.data() + (token * heads + head) * head_dim;
            for (int64_t pair = 0; pair < pairs; ++pair) {
                const double exponent =
                    -2.0 * static_cast<double>(pair) / static_cast<double>(n_rot);
                const double theta = absolute * std::pow(freq_base, exponent);
                const float cosine = static_cast<float>(std::cos(theta));
                const float sine = static_cast<float>(std::sin(theta));
                const float first = head_values[pair * 2];
                const float second = head_values[pair * 2 + 1];
                head_values[pair * 2] = first * cosine - second * sine;
                head_values[pair * 2 + 1] = first * sine + second * cosine;
            }
        }
    }
}

// NeoX (Qwen2) pairing: rotate the first and second halves of each head.
void apply_rope_neox_reference(std::vector<float> & values, int64_t tokens, int64_t heads,
                               int64_t head_dim, int64_t n_rot, int64_t start_position,
                               double freq_base) {
    const int64_t pairs = n_rot / 2;
    for (int64_t token = 0; token < tokens; ++token) {
        const double absolute = static_cast<double>(start_position + token);
        for (int64_t head = 0; head < heads; ++head) {
            float * head_values = values.data() + (token * heads + head) * head_dim;
            for (int64_t pair = 0; pair < pairs; ++pair) {
                const double exponent =
                    -2.0 * static_cast<double>(pair) / static_cast<double>(n_rot);
                const double theta = absolute * std::pow(freq_base, exponent);
                const float cosine = static_cast<float>(std::cos(theta));
                const float sine = static_cast<float>(std::sin(theta));
                const float first = head_values[pair];
                const float second = head_values[head_dim / 2 + pair];
                head_values[pair] = first * cosine - second * sine;
                head_values[head_dim / 2 + pair] = first * sine + second * cosine;
            }
        }
    }
}

struct Runner {
    OpenCLRuntime & runtime;
    std::vector<OperatorResult> results;
    int64_t repeat = 3;

    void measure(void * kernel, const std::vector<size_t> & global,
                 const std::vector<size_t> & local, const std::vector<KernelArg> & args,
                 double & wall, double & device) {
        runtime.run(kernel, global, local, args); // warmup
        std::vector<double> walls;
        std::vector<double> devices;
        for (int64_t run = 0; run < repeat; ++run) {
            const RunStats stats = runtime.run(kernel, global, local, args);
            walls.push_back(stats.wall_seconds);
            devices.push_back(stats.device_seconds);
        }
        std::sort(walls.begin(), walls.end());
        std::sort(devices.begin(), devices.end());
        wall = walls[walls.size() / 2];
        device = devices[devices.size() / 2];
    }

    // In-place kernels (RoPE, softmax) must be executed once per input state.
    void measure_once(void * kernel, const std::vector<size_t> & global,
                      const std::vector<size_t> & local,
                      const std::vector<KernelArg> & args, double & wall, double & device) {
        const RunStats stats = runtime.run(kernel, global, local, args);
        wall = stats.wall_seconds;
        device = stats.device_seconds;
    }

    void add(const std::string & name, const std::string & shape, const Comparison & comparison,
             double tolerance, double wall, double device,
             const std::optional<std::string> & note = std::nullopt) {
        OperatorResult result;
        result.name = name;
        result.shape = shape;
        result.max_abs = comparison.max_abs;
        result.mean_abs = comparison.mean_abs;
        result.tolerance = tolerance;
        result.passed = comparison.all_finite && comparison.max_abs <= tolerance;
        result.wall_seconds = wall;
        result.device_seconds = device;
        result.note = note;
        results.push_back(std::move(result));
    }
};

std::vector<float> read_float_buffer(OpenCLRuntime & runtime, void * buffer, size_t elements) {
    std::vector<float> values(elements);
    runtime.read_buffer(buffer, values.data(), elements * sizeof(float));
    return values;
}

// Loads the first `rows` rows of a tensor and returns both the quantized bytes
// and the float32 reference orientation [rows][cols].
struct TensorSlice {
    std::vector<uint8_t> bytes;
    std::vector<float> reference;
    std::string type;
    int64_t rows = 0;
    int64_t cols = 0;
};

std::string fused_suffix(const std::string & type) {
    if (type == "Q4_K") return "q4k";
    if (type == "Q6_K") return "q6k";
    if (type == "Q8_0") return "q8_0";
    if (type == "Q5_0") return "q5_0";
    if (type == "Q4_0") return "q4_0";
    if (type == "Q4_1") return "q4_1";
    if (type == "Q5_1") return "q5_1";
    return "";
}

TensorSlice load_slice(const GgufModel & model, const std::string & name, int64_t rows_requested) {
    const TensorInfo & info = model.tensor(name);
    if (info.shape.size() < 2) {
        throw UnsupportedOperationError("tensor " + name + " is not a matrix");
    }
    const int64_t cols = static_cast<int64_t>(info.shape[0]);
    const int64_t available = static_cast<int64_t>(info.shape[1]);
    const int64_t rows = std::min(rows_requested, available);
    const uint64_t row_bytes = info.nbytes / static_cast<uint64_t>(available);
    TensorSlice slice;
    slice.bytes = model.tensor_bytes(name);
    slice.bytes.resize(static_cast<size_t>(row_bytes * static_cast<uint64_t>(rows)));
    slice.type = info.type_name;
    slice.rows = rows;
    slice.cols = cols;
    slice.reference = dequantize_tensor(slice.bytes, info.type_name,
                                        {static_cast<uint64_t>(cols), static_cast<uint64_t>(rows)});
    return slice;
}

std::vector<uint8_t> make_q5k_matrix(int64_t rows, int64_t cols) {
    if (cols % 256 != 0) {
        throw Error("synthetic Q5_K gate requires cols multiple of 256", ExitCode::failure,
                    "opencl_check");
    }
    const int64_t blocks = cols / 256;
    std::vector<uint8_t> bytes(static_cast<size_t>(rows * blocks * 176), 0);
    for (int64_t row = 0; row < rows; ++row) {
        for (int64_t b = 0; b < blocks; ++b) {
            uint8_t * blk = bytes.data() + (row * blocks + b) * 176;
            const uint16_t d = float_to_half(1.0f);
            const uint16_t dmin = float_to_half(0.0f);
            blk[0] = static_cast<uint8_t>(d & 0xFF);
            blk[1] = static_cast<uint8_t>(d >> 8);
            blk[2] = static_cast<uint8_t>(dmin & 0xFF);
            blk[3] = static_cast<uint8_t>(dmin >> 8);
            for (int j = 0; j < 4; ++j) {
                blk[4 + j] = 1;  // sc[0..3]
                blk[8 + j] = 0;  // mn[0..3]
                blk[12 + j] = 1; // sc[4..7], mn[4..7]
            }
            const uint8_t qh = (row & 1) ? 0xFF : 0x00;
            const uint8_t qs = ((row >> 1) & 1) ? 0xFF : 0x00;
            std::fill(blk + 16, blk + 48, qh);
            std::fill(blk + 48, blk + 176, qs);
        }
    }
    return bytes;
}

std::vector<uint8_t> make_float16_matrix(const std::vector<float> & values, bool bf16) {
    std::vector<uint8_t> bytes(values.size() * 2);
    for (size_t index = 0; index < values.size(); ++index) {
        uint16_t bits = 0;
        if (bf16) {
            uint32_t raw = 0;
            std::memcpy(&raw, &values[index], sizeof(raw));
            bits = static_cast<uint16_t>(raw >> 16);
        } else {
            bits = float_to_half(values[index]);
        }
        bytes[index * 2] = static_cast<uint8_t>(bits & 0xFF);
        bytes[index * 2 + 1] = static_cast<uint8_t>(bits >> 8);
    }
    return bytes;
}

void run_synthetic_matvec(OpenCLRuntime & runtime, Runner & runner,
                          const std::string & type, const std::string & kernel_name,
                          const std::vector<uint8_t> & bytes,
                          const std::vector<float> & reference, int64_t rows, int64_t cols) {
    for (int64_t tokens : {static_cast<int64_t>(1), static_cast<int64_t>(8)}) {
        std::vector<float> input(static_cast<size_t>(tokens * cols));
        std::vector<float> expected(static_cast<size_t>(tokens * rows));
        for (int64_t token = 0; token < tokens; ++token) {
            const std::vector<float> row =
                random_vector(static_cast<size_t>(cols), 700 + token);
            std::copy(row.begin(), row.end(), input.begin() + token * cols);
            std::vector<float> result;
            matvec(reference, rows, cols, row, result);
            std::copy(result.begin(), result.end(), expected.begin() + token * rows);
        }
        void * weights = runtime.create_buffer(bytes.data(), bytes.size());
        void * x = runtime.create_buffer(input.data(), input.size() * sizeof(float));
        void * out = runtime.create_empty_buffer(expected.size() * sizeof(float));
        void * kernel = runtime.kernel(kernel_name);
        const std::vector<KernelArg> args = {
            KernelArg::buffer_arg(weights), KernelArg::buffer_arg(x),
            KernelArg::buffer_arg(out),
            KernelArg::int_arg(static_cast<int32_t>(cols)), KernelArg::int_arg(0)};
        double wall = 0.0;
        double device_seconds = 0.0;
        runner.measure(kernel, {static_cast<size_t>(rows), static_cast<size_t>(tokens)}, {},
                       args, wall, device_seconds);
        runner.add(kernel_name,
                   std::to_string(tokens) + "x" + std::to_string(rows) + "x" +
                       std::to_string(cols),
                   compare(read_float_buffer(runtime, out, expected.size()), expected), 5e-3,
                   wall, device_seconds);
        runner.results.back().tensor_type = type;
    }
}

void run_synthetic_embedding(OpenCLRuntime & runtime, Runner & runner,
                             const std::string & type, const std::string & kernel_name,
                             const std::vector<uint8_t> & bytes,
                             const std::vector<float> & reference, int64_t rows,
                             int64_t cols, bool scalar) {
    std::vector<int32_t> ids(static_cast<size_t>(rows));
    std::iota(ids.begin(), ids.end(), 0);
    void * weights = runtime.create_buffer(bytes.data(), bytes.size());
    void * id_buffer = runtime.create_buffer(ids.data(), ids.size() * sizeof(int32_t));
    void * out = runtime.create_empty_buffer(reference.size() * sizeof(float));
    void * kernel = runtime.kernel(kernel_name);
    const std::vector<KernelArg> args = {
        KernelArg::buffer_arg(weights), KernelArg::buffer_arg(id_buffer),
        KernelArg::buffer_arg(out), KernelArg::int_arg(static_cast<int32_t>(cols))};
    const size_t columns =
        static_cast<size_t>(scalar ? cols : cols / 256);
    double wall = 0.0;
    double device_seconds = 0.0;
    runner.measure(kernel, {static_cast<size_t>(rows), columns}, {}, args, wall,
                   device_seconds);
    runner.add(kernel_name, std::to_string(rows) + "x" + std::to_string(cols),
               compare(read_float_buffer(runtime, out, reference.size()), reference), 5e-3,
               wall, device_seconds);
    runner.results.back().tensor_type = type;
}

} // namespace

Json run_operator_checks(const std::string & model_path,
                         const std::optional<std::string> & model_sha256,
                         const std::optional<std::string> & device_filter, int64_t repeat) {
    repeat = std::max<int64_t>(1, repeat);
    const OpenCLDeviceInfo device = select_opencl_device(device_filter);
    OpenCLRuntime runtime(device);
    std::string options = device.half_storage ? "-DENABLE_FP16" : "";
    const bool intel_blocks = device.supports_intel_sg8_blocks();
    if (intel_blocks) options += " -DIH_SMOLLM3_INTEL";
    const KernelBuildInfo build = runtime.build(kLlamaOpsSource, options);
    const bool subgroup8 =
        std::find(device.subgroup_sizes.begin(), device.subgroup_sizes.end(), 8u) !=
        device.subgroup_sizes.end();
    Runner runner{runtime, {}, repeat};
    std::vector<std::string> skipped;

    // RMSNorm 4 x 2048.
    {
        const int64_t rows = 4;
        const int64_t cols = 2048;
        auto x = random_vector(static_cast<size_t>(rows * cols), 20261128);
        auto weight = random_vector(static_cast<size_t>(cols), 20261129);
        for (auto & value : weight) value = 1.0f + value * 0.05f;
        std::vector<float> expected(static_cast<size_t>(rows * cols));
        rms_norm_rows(x.data(), weight.data(), expected.data(), rows, cols, 1e-5f);
        void * x_buffer = runtime.create_buffer(x.data(), x.size() * sizeof(float));
        void * w_buffer = runtime.create_buffer(weight.data(), weight.size() * sizeof(float));
        void * out_buffer = runtime.create_empty_buffer(expected.size() * sizeof(float));
        void * kernel = runtime.kernel("rmsnorm_f32");
        const std::vector<KernelArg> args = {
            KernelArg::buffer_arg(x_buffer), KernelArg::buffer_arg(w_buffer),
            KernelArg::buffer_arg(out_buffer), KernelArg::float_arg(1e-5f),
            KernelArg::int_arg(static_cast<int32_t>(cols))};
        double wall = 0.0;
        double device_seconds = 0.0;
        runner.measure(kernel, {static_cast<size_t>(rows)}, {}, args, wall, device_seconds);
        const auto actual = read_float_buffer(runtime, out_buffer, expected.size());
        runner.add("rmsnorm_f32", "4x2048", compare(actual, expected), 2e-4, wall,
                   device_seconds);
    }

    // Residual add.
    {
        const int64_t n = 4096;
        auto a = random_vector(static_cast<size_t>(n), 11);
        auto b = random_vector(static_cast<size_t>(n), 12);
        std::vector<float> expected(static_cast<size_t>(n));
        for (int64_t index = 0; index < n; ++index) expected[index] = a[index] + b[index];
        void * a_buffer = runtime.create_buffer(a.data(), a.size() * sizeof(float));
        void * b_buffer = runtime.create_buffer(b.data(), b.size() * sizeof(float));
        void * out_buffer = runtime.create_empty_buffer(expected.size() * sizeof(float));
        void * kernel = runtime.kernel("add_f32");
        const std::vector<KernelArg> args = {
            KernelArg::buffer_arg(a_buffer), KernelArg::buffer_arg(b_buffer),
            KernelArg::buffer_arg(out_buffer), KernelArg::int_arg(static_cast<int32_t>(n))};
        double wall = 0.0;
        double device_seconds = 0.0;
        runner.measure(kernel, {static_cast<size_t>(n)}, {}, args, wall, device_seconds);
        runner.add("add_f32", "4096", compare(read_float_buffer(runtime, out_buffer, expected.size()),
                                              expected),
                   1e-6, wall, device_seconds);
    }

    // Bias add used by Qwen2 Q/K/V projections (row-major [tokens, dim]).
    {
        const int64_t tokens = 3;
        const int64_t dim = 7;
        auto values = random_vector(static_cast<size_t>(tokens * dim), 24);
        auto bias = random_vector(static_cast<size_t>(dim), 25);
        std::vector<float> expected = values;
        for (int64_t token = 0; token < tokens; ++token) {
            for (int64_t index = 0; index < dim; ++index) {
                expected[static_cast<size_t>(token * dim + index)] += bias[index];
            }
        }
        void * value_buffer = runtime.create_buffer(values.data(), values.size() * sizeof(float));
        void * bias_buffer = runtime.create_buffer(bias.data(), bias.size() * sizeof(float));
        void * kernel = runtime.kernel("add_bias_f32");
        const std::vector<KernelArg> args = {
            KernelArg::buffer_arg(value_buffer), KernelArg::buffer_arg(bias_buffer),
            KernelArg::int_arg(static_cast<int32_t>(dim)),
            KernelArg::int_arg(static_cast<int32_t>(tokens * dim))};
        double wall = 0.0;
        double device_seconds = 0.0;
        runner.measure_once(kernel, {static_cast<size_t>(tokens * dim)}, {}, args, wall,
                            device_seconds);
        runner.add("add_bias_f32", "3x7",
                   compare(read_float_buffer(runtime, value_buffer, expected.size()), expected),
                   1e-6, wall, device_seconds);
    }

    // Fused residual add + RMSNorm (small-model fusion path).
    {
        const int64_t rows = 4;
        const int64_t cols = 2048;
        auto a = random_vector(static_cast<size_t>(rows * cols), 31);
        auto b = random_vector(static_cast<size_t>(rows * cols), 32);
        auto weight = random_vector(static_cast<size_t>(cols), 33);
        for (auto & value : weight) value = 1.0f + value * 0.05f;
        std::vector<float> expected_x(static_cast<size_t>(rows * cols));
        for (int64_t index = 0; index < rows * cols; ++index) {
            expected_x[index] = a[index] + b[index];
        }
        std::vector<float> expected_norm(static_cast<size_t>(rows * cols));
        rms_norm_rows(expected_x.data(), weight.data(), expected_norm.data(), rows, cols, 1e-5f);
        void * a_buffer = runtime.create_buffer(a.data(), a.size() * sizeof(float));
        void * b_buffer = runtime.create_buffer(b.data(), b.size() * sizeof(float));
        void * w_buffer = runtime.create_buffer(weight.data(), weight.size() * sizeof(float));
        void * x_buffer =
            runtime.create_empty_buffer(expected_x.size() * sizeof(float));
        void * norm_buffer =
            runtime.create_empty_buffer(expected_norm.size() * sizeof(float));
        void * kernel = runtime.kernel("add_rmsnorm_f32");
        const std::vector<KernelArg> args = {
            KernelArg::buffer_arg(a_buffer), KernelArg::buffer_arg(b_buffer),
            KernelArg::buffer_arg(w_buffer), KernelArg::buffer_arg(x_buffer),
            KernelArg::buffer_arg(norm_buffer), KernelArg::float_arg(1e-5f),
            KernelArg::int_arg(static_cast<int32_t>(cols))};
        double wall = 0.0;
        double device_seconds = 0.0;
        runner.measure(kernel, {static_cast<size_t>(rows)}, {}, args, wall, device_seconds);
        runner.add("add_rmsnorm_f32_x", "4x2048",
                   compare(read_float_buffer(runtime, x_buffer, expected_x.size()),
                           expected_x),
                   2e-4, wall, device_seconds);
        runner.add("add_rmsnorm_f32_norm", "4x2048",
                   compare(read_float_buffer(runtime, norm_buffer, expected_norm.size()),
                           expected_norm),
                   2e-4, wall, device_seconds);
    }

    // Workgroup-per-row fused residual+RMSNorm for small n_embd (SmolLM2 576).
    {
        const int64_t rows = 4;
        const int64_t cols = 576;
        auto a = random_vector(static_cast<size_t>(rows * cols), 41);
        auto b = random_vector(static_cast<size_t>(rows * cols), 42);
        auto weight = random_vector(static_cast<size_t>(cols), 43);
        for (auto & value : weight) value = 1.0f + value * 0.05f;
        std::vector<float> expected_x(static_cast<size_t>(rows * cols));
        for (int64_t index = 0; index < rows * cols; ++index) {
            expected_x[index] = a[index] + b[index];
        }
        std::vector<float> expected_norm(static_cast<size_t>(rows * cols));
        rms_norm_rows(expected_x.data(), weight.data(), expected_norm.data(), rows, cols, 1e-5f);
        void * a_buffer = runtime.create_buffer(a.data(), a.size() * sizeof(float));
        void * b_buffer = runtime.create_buffer(b.data(), b.size() * sizeof(float));
        void * w_buffer = runtime.create_buffer(weight.data(), weight.size() * sizeof(float));
        void * x_buffer = runtime.create_empty_buffer(expected_x.size() * sizeof(float));
        void * norm_buffer = runtime.create_empty_buffer(expected_norm.size() * sizeof(float));
        void * kernel = runtime.kernel("add_rmsnorm_f32_wg");
        const std::vector<KernelArg> args = {
            KernelArg::buffer_arg(a_buffer), KernelArg::buffer_arg(b_buffer),
            KernelArg::buffer_arg(w_buffer), KernelArg::buffer_arg(x_buffer),
            KernelArg::buffer_arg(norm_buffer), KernelArg::float_arg(1e-5f),
            KernelArg::int_arg(static_cast<int32_t>(cols))};
        double wall = 0.0;
        double device_seconds = 0.0;
        runner.measure(kernel, {static_cast<size_t>(rows * 128)}, {128}, args, wall,
                       device_seconds);
        runner.add("add_rmsnorm_f32_wg_x", "4x576",
                   compare(read_float_buffer(runtime, x_buffer, expected_x.size()), expected_x),
                   2e-4, wall, device_seconds);
        runner.add("add_rmsnorm_f32_wg_norm", "4x576",
                   compare(read_float_buffer(runtime, norm_buffer, expected_norm.size()),
                           expected_norm),
                   2e-4, wall, device_seconds);
    }

    // F32 matvec with a non-multiple row count.
    {
        const int64_t rows = 513;
        const int64_t cols = 1000;
        auto matrix = random_vector(static_cast<size_t>(rows * cols), 21);
        auto vector = random_vector(static_cast<size_t>(cols), 22);
        std::vector<float> expected;
        matvec(matrix, rows, cols, vector, expected);
        void * matrix_buffer = runtime.create_buffer(matrix.data(), matrix.size() * sizeof(float));
        void * vector_buffer = runtime.create_buffer(vector.data(), vector.size() * sizeof(float));
        void * out_buffer = runtime.create_empty_buffer(expected.size() * sizeof(float));
        void * kernel = runtime.kernel("matvec_f32");
        const std::vector<KernelArg> args = {
            KernelArg::buffer_arg(matrix_buffer), KernelArg::buffer_arg(vector_buffer),
            KernelArg::buffer_arg(out_buffer), KernelArg::int_arg(static_cast<int32_t>(cols))};
        double wall = 0.0;
        double device_seconds = 0.0;
        runner.measure(kernel, {static_cast<size_t>(rows)}, {}, args, wall, device_seconds);
        runner.add("matvec_f32", "513x1000",
                   compare(read_float_buffer(runtime, out_buffer, expected.size()), expected),
                   2e-3, wall, device_seconds);
    }

    // RoPE position 7 and position 0 (identity).
    {
        const int64_t heads = 5;
        const int64_t head_dim = 8;
        const int64_t n_rot = 8;
        auto values = random_vector(static_cast<size_t>(heads * head_dim), 31);
        std::vector<float> factors(static_cast<size_t>(n_rot / 2), 1.0f);
        for (int64_t position : {7, 0}) {
            auto expected = values;
            apply_rope_reference(expected, 1, heads, head_dim, n_rot, position, 10000.0);
            void * x_buffer = runtime.create_buffer(values.data(), values.size() * sizeof(float));
            void * f_buffer = runtime.create_buffer(factors.data(), factors.size() * sizeof(float));
            void * kernel = runtime.kernel("rope_f32");
            const std::vector<KernelArg> args = {
                KernelArg::buffer_arg(x_buffer), KernelArg::buffer_arg(f_buffer),
                KernelArg::int_arg(static_cast<int32_t>(position)),
                KernelArg::int_arg(static_cast<int32_t>(heads)),
                KernelArg::int_arg(static_cast<int32_t>(head_dim)),
                KernelArg::int_arg(static_cast<int32_t>(n_rot)),
                KernelArg::float_arg(10000.0f)};
            double wall = 0.0;
            double device_seconds = 0.0;
            runner.measure_once(kernel,
                                {static_cast<size_t>(n_rot / 2), static_cast<size_t>(heads)}, {},
                                args, wall, device_seconds);
            const double tolerance = position == 0 ? 1e-6 : 2e-4;
            runner.add(position == 0 ? "rope_f32_pos0" : "rope_f32_pos7",
                       "5x8 heads, dim 8", compare(read_float_buffer(runtime, x_buffer,
                                                                     expected.size()),
                                                    expected),
                       tolerance, wall, device_seconds);
        }
    }

    // RoPE batch (prefill path).
    {
        const int64_t tokens = 4;
        const int64_t heads = 2;
        const int64_t head_dim = 8;
        const int64_t n_rot = 8;
        const int64_t start_position = 3;
        auto values = random_vector(static_cast<size_t>(tokens * heads * head_dim), 32);
        std::vector<float> factors(static_cast<size_t>(n_rot / 2), 1.0f);
        auto expected = values;
        apply_rope_reference(expected, tokens, heads, head_dim, n_rot, start_position, 10000.0);
        void * x_buffer = runtime.create_buffer(values.data(), values.size() * sizeof(float));
        void * f_buffer = runtime.create_buffer(factors.data(), factors.size() * sizeof(float));
        void * kernel = runtime.kernel("rope_f32_batch");
        const std::vector<KernelArg> args = {
            KernelArg::buffer_arg(x_buffer), KernelArg::buffer_arg(f_buffer),
            KernelArg::int_arg(static_cast<int32_t>(start_position)),
            KernelArg::int_arg(static_cast<int32_t>(heads)),
            KernelArg::int_arg(static_cast<int32_t>(head_dim)),
            KernelArg::int_arg(static_cast<int32_t>(n_rot)),
            KernelArg::float_arg(10000.0f),
            KernelArg::float_arg(1.0f)};
        double wall = 0.0;
        double device_seconds = 0.0;
        runner.measure_once(kernel,
                            {static_cast<size_t>(n_rot / 2), static_cast<size_t>(heads),
                             static_cast<size_t>(tokens)},
                            {}, args, wall, device_seconds);
        const auto actual = read_float_buffer(runtime, x_buffer, expected.size());
        runner.add("rope_f32_batch", "4x2x8 start 3", compare(actual, expected), 2e-4, wall,
                   device_seconds);
    }

    // NeoX RoPE batch (Qwen2 path).
    {
        const int64_t tokens = 3;
        const int64_t heads = 2;
        const int64_t head_dim = 8;
        const int64_t n_rot = 8;
        const int64_t start_position = 5;
        auto values = random_vector(static_cast<size_t>(tokens * heads * head_dim), 34);
        std::vector<float> factors(static_cast<size_t>(n_rot / 2), 1.0f);
        auto expected = values;
        apply_rope_neox_reference(expected, tokens, heads, head_dim, n_rot, start_position,
                                  10000.0);
        void * x_buffer = runtime.create_buffer(values.data(), values.size() * sizeof(float));
        void * f_buffer = runtime.create_buffer(factors.data(), factors.size() * sizeof(float));
        void * kernel = runtime.kernel("rope_f32_batch_neox");
        const std::vector<KernelArg> args = {
            KernelArg::buffer_arg(x_buffer), KernelArg::buffer_arg(f_buffer),
            KernelArg::int_arg(static_cast<int32_t>(start_position)),
            KernelArg::int_arg(static_cast<int32_t>(heads)),
            KernelArg::int_arg(static_cast<int32_t>(head_dim)),
            KernelArg::int_arg(static_cast<int32_t>(n_rot)),
            KernelArg::float_arg(10000.0f),
            KernelArg::float_arg(1.0f)};
        double wall = 0.0;
        double device_seconds = 0.0;
        runner.measure_once(kernel,
                            {static_cast<size_t>(n_rot / 2), static_cast<size_t>(heads),
                             static_cast<size_t>(tokens)},
                            {}, args, wall, device_seconds);
        runner.add("rope_f32_batch_neox", "3x2x8 start 5",
                   compare(read_float_buffer(runtime, x_buffer, expected.size()), expected),
                   2e-4, wall, device_seconds);
    }

    // Tied maxima in different lanes, with the lower token in the later lane.
    {
        constexpr int32_t vocab = 4099;
        std::vector<float> logits(3 * vocab, -3.0f);
        logits[511] = logits[4096] = 2.0f;
        logits[vocab] = std::numeric_limits<float>::quiet_NaN();
        logits[vocab + 75] = std::numeric_limits<float>::infinity();
        logits[2 * vocab - 1] = -1.0f;
        std::fill(logits.begin() + 2 * vocab, logits.end(), -std::numeric_limits<float>::infinity());
        void * input = runtime.create_buffer(logits.data(), logits.size() * sizeof(float));
        void * partial = runtime.create_empty_buffer(3 * 32 * sizeof(int32_t));
        void * output = runtime.create_empty_buffer(3 * sizeof(int32_t));
        double wall1, wall2, device1, device2;
        runner.measure_once(runtime.kernel("greedy_candidates"), {2048, 3}, {64, 1},
                            {KernelArg::buffer_arg(input), KernelArg::int_arg(vocab),
                             KernelArg::buffer_arg(partial)}, wall1, device1);
        runner.measure_once(runtime.kernel("greedy_winner"), {3}, {},
                            {KernelArg::buffer_arg(input), KernelArg::buffer_arg(partial),
                             KernelArg::int_arg(32), KernelArg::int_arg(vocab),
                             KernelArg::buffer_arg(output)}, wall2, device2);
        int32_t winners[3];
        runtime.read_buffer(output, winners, sizeof(winners));
        runner.add("greedy_argmax", "3x4099 logits, tied maxima, NaN and infinity",
                   compare(std::vector<float>(winners, winners + 3), {511.0f, 4098.0f, 0.0f}),
                   0.0, wall1 + wall2, device1 + device2);
    }

    // KV write.
    {
        const int64_t tokens = 3;
        const int64_t kv_dim = 8;
        const int64_t capacity = 6;
        const int64_t start_position = 2;
        auto source = random_vector(static_cast<size_t>(tokens * kv_dim), 41);
        std::vector<float> destination(static_cast<size_t>(capacity * kv_dim), 0.0f);
        std::vector<float> expected = destination;
        for (int64_t token = 0; token < tokens; ++token) {
            for (int64_t index = 0; index < kv_dim; ++index) {
                expected[static_cast<size_t>((start_position + token) * kv_dim + index)] =
                    source[static_cast<size_t>(token * kv_dim + index)];
            }
        }
        void * src_buffer = runtime.create_buffer(source.data(), source.size() * sizeof(float));
        void * dst_buffer = runtime.create_buffer(destination.data(), destination.size() * sizeof(float));
        void * kernel = runtime.kernel("kv_write_f32");
        const std::vector<KernelArg> args = {
            KernelArg::buffer_arg(src_buffer), KernelArg::buffer_arg(dst_buffer),
            KernelArg::int_arg(static_cast<int32_t>(start_position)),
            KernelArg::int_arg(static_cast<int32_t>(kv_dim)),
            KernelArg::int_arg(static_cast<int32_t>(capacity)), KernelArg::buffer_arg(nullptr),
            KernelArg::int_arg(0), KernelArg::int_arg(0),
            KernelArg::int_arg(0)};
        double wall = 0.0;
        double device_seconds = 0.0;
        runner.measure(kernel,
                       {static_cast<size_t>(tokens), static_cast<size_t>(kv_dim)}, {}, args,
                       wall, device_seconds);
        runner.add("kv_write_f32", "3x8 start 2",
                   compare(read_float_buffer(runtime, dst_buffer, expected.size()), expected),
                   1e-6, wall, device_seconds);
    }

    // Causal attention: scores, softmax and output, compared stage by stage.
    {
        const int64_t tokens = 3;
        const int64_t sequence = 5;
        const int64_t n_heads = 2;
        const int64_t n_kv = 1;
        const int64_t head_dim = 4;
        const int64_t start_position = 2;
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        auto q = random_vector(static_cast<size_t>(tokens * n_heads * head_dim), 51);
        auto k_cache = random_vector(static_cast<size_t>(sequence * n_kv * head_dim), 52);
        auto v_cache = random_vector(static_cast<size_t>(sequence * n_kv * head_dim), 53);
        std::vector<float> expected_scores(static_cast<size_t>(tokens * n_heads * sequence));
        for (int64_t token = 0; token < tokens; ++token) {
            for (int64_t head = 0; head < n_heads; ++head) {
                for (int64_t position = 0; position < sequence; ++position) {
                    float sum = 0.0f;
                    for (int64_t dim = 0; dim < head_dim; ++dim) {
                        sum += q[static_cast<size_t>((token * n_heads + head) * head_dim + dim)] *
                               k_cache[static_cast<size_t>((position * n_kv) * head_dim + dim)];
                    }
                    expected_scores[static_cast<size_t>((token * n_heads + head) * sequence +
                                                        position)] =
                        position > start_position + token ? -1.0e30f : sum * scale;
                }
            }
        }
        void * q_buffer = runtime.create_buffer(q.data(), q.size() * sizeof(float));
        void * k_buffer = runtime.create_buffer(k_cache.data(), k_cache.size() * sizeof(float));
        void * v_buffer = runtime.create_buffer(v_cache.data(), v_cache.size() * sizeof(float));
        void * scores_buffer = runtime.create_empty_buffer(expected_scores.size() * sizeof(float));
        void * scores_kernel = runtime.kernel("attention_scores_f32");
        const std::vector<KernelArg> scores_args = {
            KernelArg::buffer_arg(q_buffer), KernelArg::buffer_arg(k_buffer),
            KernelArg::buffer_arg(scores_buffer),
            KernelArg::int_arg(static_cast<int32_t>(start_position)),
            KernelArg::int_arg(static_cast<int32_t>(n_heads)),
            KernelArg::int_arg(static_cast<int32_t>(n_kv)),
            KernelArg::int_arg(static_cast<int32_t>(head_dim)), KernelArg::float_arg(scale),
            KernelArg::int_arg(0), KernelArg::int_arg(static_cast<int32_t>(sequence)), KernelArg::buffer_arg(nullptr),
            KernelArg::int_arg(0), KernelArg::int_arg(0),
            KernelArg::int_arg(0)};
        double wall = 0.0;
        double device_seconds = 0.0;
        runner.measure(scores_kernel,
                       {static_cast<size_t>(tokens), static_cast<size_t>(n_heads),
                        static_cast<size_t>(sequence)},
                       {}, scores_args, wall, device_seconds);
        const auto actual_scores = read_float_buffer(runtime, scores_buffer, expected_scores.size());
        // Masked entries use -1e30; compare them before softmax with a bounded
        // difference so the printed metric is meaningful.
        Comparison scores_comparison;
        for (size_t index = 0; index < actual_scores.size(); ++index) {
            const double difference = std::fabs(actual_scores[index] - expected_scores[index]);
            scores_comparison.max_abs = std::max(scores_comparison.max_abs, difference);
            scores_comparison.mean_abs += difference;
            scores_comparison.all_finite = scores_comparison.all_finite &&
                                           std::isfinite(actual_scores[index]);
        }
        scores_comparison.mean_abs /= static_cast<double>(actual_scores.size());
        runner.add("attention_scores_f32", "3 tokens, 5 seq, 2 heads",
                   scores_comparison, 1e-4, wall, device_seconds);

        // Reference softmax over the same sequence.
        std::vector<float> expected_probs = expected_scores;
        for (int64_t token = 0; token < tokens; ++token) {
            for (int64_t head = 0; head < n_heads; ++head) {
                float * row =
                    expected_probs.data() + (token * n_heads + head) * sequence;
                const float maximum = *std::max_element(row, row + sequence);
                float total = 0.0f;
                for (int64_t position = 0; position < sequence; ++position) {
                    row[position] = std::exp(row[position] - maximum);
                    total += row[position];
                }
                for (int64_t position = 0; position < sequence; ++position) {
                    row[position] /= total;
                }
            }
        }
        void * softmax_kernel = runtime.kernel("softmax_f32");
        const std::vector<KernelArg> softmax_args = {
            KernelArg::buffer_arg(scores_buffer),
            KernelArg::int_arg(static_cast<int32_t>(sequence))};
        runner.measure_once(softmax_kernel,
                            {static_cast<size_t>(tokens), static_cast<size_t>(n_heads)}, {},
                            softmax_args, wall, device_seconds);
        runner.add("softmax_f32", "3 tokens, 2 heads, 5 seq",
                   compare(read_float_buffer(runtime, scores_buffer, expected_probs.size()),
                           expected_probs),
                   1e-5, wall, device_seconds);

        std::vector<float> expected_output(static_cast<size_t>(tokens * n_heads * head_dim));
        for (int64_t token = 0; token < tokens; ++token) {
            for (int64_t head = 0; head < n_heads; ++head) {
                for (int64_t dim = 0; dim < head_dim; ++dim) {
                    float sum = 0.0f;
                    for (int64_t position = 0; position < sequence; ++position) {
                        sum += expected_probs[static_cast<size_t>(
                                   (token * n_heads + head) * sequence + position)] *
                               v_cache[static_cast<size_t>((position * n_kv) * head_dim + dim)];
                    }
                    expected_output[static_cast<size_t>((token * n_heads + head) * head_dim +
                                                        dim)] = sum;
                }
            }
        }
        void * output_buffer = runtime.create_empty_buffer(expected_output.size() * sizeof(float));
        void * output_kernel = runtime.kernel("attention_out_f32");
        const std::vector<KernelArg> output_args = {
            KernelArg::buffer_arg(scores_buffer), KernelArg::buffer_arg(v_buffer),
            KernelArg::buffer_arg(output_buffer),
            KernelArg::int_arg(static_cast<int32_t>(sequence)),
            KernelArg::int_arg(static_cast<int32_t>(n_heads)),
            KernelArg::int_arg(static_cast<int32_t>(n_kv)),
            KernelArg::int_arg(static_cast<int32_t>(head_dim)),
            KernelArg::int_arg(static_cast<int32_t>(sequence)), KernelArg::buffer_arg(nullptr),
            KernelArg::int_arg(0), KernelArg::int_arg(0),
            KernelArg::int_arg(0)};
        runner.measure(output_kernel,
                       {static_cast<size_t>(head_dim), static_cast<size_t>(n_heads),
                        static_cast<size_t>(tokens)},
                       {}, output_args, wall, device_seconds);
        runner.add("attention_out_f32", "3 tokens, 2 heads, 4 dim",
                   compare(read_float_buffer(runtime, output_buffer, expected_output.size()),
                           expected_output),
                   1e-5, wall, device_seconds);

        void * fused_buffer =
            runtime.create_empty_buffer(expected_output.size() * sizeof(float));
        void * fused_kernel = runtime.kernel("attention_fused_f32");
        const std::vector<KernelArg> fused_args = {
            KernelArg::buffer_arg(q_buffer), KernelArg::buffer_arg(k_buffer),
            KernelArg::buffer_arg(v_buffer), KernelArg::buffer_arg(fused_buffer),
            KernelArg::int_arg(static_cast<int32_t>(start_position)),
            KernelArg::int_arg(static_cast<int32_t>(n_heads)),
            KernelArg::int_arg(static_cast<int32_t>(n_kv)),
            KernelArg::int_arg(static_cast<int32_t>(head_dim)),
            KernelArg::float_arg(scale),
            KernelArg::int_arg(static_cast<int32_t>(sequence)),
            KernelArg::int_arg(0),
            KernelArg::int_arg(static_cast<int32_t>(sequence)), KernelArg::buffer_arg(nullptr),
            KernelArg::int_arg(0), KernelArg::int_arg(0),
            KernelArg::int_arg(0)};
        runner.measure(fused_kernel,
                       {static_cast<size_t>(tokens * head_dim),
                        static_cast<size_t>(n_heads)},
                       {static_cast<size_t>(head_dim), 1}, fused_args, wall, device_seconds);
        runner.add("attention_fused_f32", "3 tokens, 5 seq, 2 heads, 4 dim",
                   compare(read_float_buffer(runtime, fused_buffer, expected_output.size()),
                           expected_output),
                   1e-5, wall, device_seconds);

        // Flash Attention: online softmax, one token seeing the full sequence,
        // GQA (4 heads / 2 KV heads). Covers the shape boundaries of P1.1.
        for (const int64_t sequence : {1, 127, 128, 129, 512, 2048, 8192}) {
            const int64_t flash_tokens = 1;
            const int64_t flash_heads = 4;
            const int64_t flash_kv = 2;
            const int64_t flash_dim = 8;
            const int64_t start = sequence - 1;
            const float flash_scale = 1.0f / std::sqrt(static_cast<float>(flash_dim));
            auto flash_q = random_vector(
                static_cast<size_t>(flash_tokens * flash_heads * flash_dim),
                100 + static_cast<int>(sequence));
            auto flash_k = random_vector(
                static_cast<size_t>(sequence * flash_kv * flash_dim),
                200 + static_cast<int>(sequence));
            auto flash_v = random_vector(
                static_cast<size_t>(sequence * flash_kv * flash_dim),
                300 + static_cast<int>(sequence));
            std::vector<float> flash_expected(
                static_cast<size_t>(flash_tokens * flash_heads * flash_dim));
            const int64_t group = flash_heads / flash_kv;
            for (int64_t head = 0; head < flash_heads; ++head) {
                const int64_t kv_head = head / group;
                for (int64_t dim = 0; dim < flash_dim; ++dim) {
                    float maximum = -1.0e30f;
                    float total = 0.0f;
                    float accumulator = 0.0f;
                    for (int64_t position = 0; position <= start; ++position) {
                        float dot = 0.0f;
                        for (int64_t d = 0; d < flash_dim; ++d) {
                            dot += flash_q[static_cast<size_t>(head * flash_dim + d)] *
                                   flash_k[static_cast<size_t>(
                                       (position * flash_kv + kv_head) * flash_dim + d)];
                        }
                        const float score = dot * flash_scale;
                        const float next = std::max(maximum, score);
                        const float alpha = std::exp(maximum - next);
                        const float probability = std::exp(score - next);
                        total = total * alpha + probability;
                        accumulator =
                            accumulator * alpha +
                            probability * flash_v[static_cast<size_t>(
                                             (position * flash_kv + kv_head) * flash_dim + dim)];
                        maximum = next;
                    }
                    flash_expected[static_cast<size_t>(head * flash_dim + dim)] =
                        total > 0.0f ? accumulator / total : 0.0f;
                }
            }
            void * flash_q_buffer =
                runtime.create_buffer(flash_q.data(), flash_q.size() * sizeof(float));
            void * flash_k_buffer =
                runtime.create_buffer(flash_k.data(), flash_k.size() * sizeof(float));
            void * flash_v_buffer =
                runtime.create_buffer(flash_v.data(), flash_v.size() * sizeof(float));
            void * flash_out =
                runtime.create_empty_buffer(flash_expected.size() * sizeof(float));
            void * flash_kernel = runtime.kernel("attention_flash_f32");
            const std::vector<KernelArg> flash_args = {
                KernelArg::buffer_arg(flash_q_buffer), KernelArg::buffer_arg(flash_k_buffer),
                KernelArg::buffer_arg(flash_v_buffer), KernelArg::buffer_arg(flash_out),
                KernelArg::int_arg(static_cast<int32_t>(start)),
                KernelArg::int_arg(static_cast<int32_t>(flash_heads)),
                KernelArg::int_arg(static_cast<int32_t>(flash_kv)),
                KernelArg::int_arg(static_cast<int32_t>(flash_dim)),
                KernelArg::float_arg(flash_scale),
                KernelArg::int_arg(0),
                KernelArg::int_arg(static_cast<int32_t>(sequence)), KernelArg::buffer_arg(nullptr),
            KernelArg::int_arg(0), KernelArg::int_arg(0),
            KernelArg::int_arg(0)};
            runner.measure(flash_kernel,
                           {static_cast<size_t>(flash_tokens * flash_dim),
                            static_cast<size_t>(flash_heads)},
                           {static_cast<size_t>(flash_dim), 1}, flash_args, wall,
                           device_seconds);
            runner.add("attention_flash_f32",
                       "1 token, seq " + std::to_string(sequence) + ", GQA",
                       compare(read_float_buffer(runtime, flash_out, flash_expected.size()),
                               flash_expected),
                       1e-5, wall, device_seconds);
        }

        // Compare both 128-channel paths with the original SG32 recurrence.
        // Nonzero starts, grouped heads and partial final tiles exercise the
        // causal bounds as well as the reduction order.
        if (intel_blocks && std::find(device.subgroup_sizes.begin(), device.subgroup_sizes.end(),
                                      32u) != device.subgroup_sizes.end()) {
            for (const int count : {1, 5}) {
                constexpr int heads = 8, kv = 2, dim = 128, start = 258;
                auto input = [&](int size, int seed) {
                    auto data = random_vector(size, seed);
                    return runtime.create_buffer(data.data(), data.size() * sizeof(float));
                };
                const size_t elements = count * heads * dim;
                const auto buf = KernelArg::buffer_arg;
                const auto arg = KernelArg::int_arg;
                const auto factor = KernelArg::float_arg(1.0f / std::sqrt(float(dim)));
                void * reference = runtime.create_empty_buffer(elements * sizeof(float));
                void * actual = runtime.create_empty_buffer(elements * sizeof(float));
                const auto query = buf(input(elements, 601));
                const auto keys = buf(input((start + count) * kv * dim, 602));
                const auto values = buf(input((start + count) * kv * dim, 603));
                runtime.run(runtime.kernel("attention_flash_f32_sg"),
                            {size_t(count * dim), heads}, {dim, 1},
                            {query, keys, values, buf(reference), arg(start), arg(heads), arg(kv),
                             arg(dim), factor, arg(0), arg(start + count), buf(nullptr),
                             arg(0), arg(0), arg(0)});
                const char * name = count == 1 ? "attention_decode_f32_128"
                                               : "attention_prefill_f32_128";
                const size_t width = count == 1 ? 128 : 32;
                runner.measure(runtime.kernel(name), {count * width, heads}, {width, 1},
                               {query, keys, values, buf(actual), arg(start), arg(heads),
                                arg(kv), factor}, wall, device_seconds);
                runner.add(name, std::to_string(count) + "x8x128 GQA",
                           compare(read_float_buffer(runtime, actual, elements),
                                   read_float_buffer(runtime, reference, elements)),
                           1e-5, wall, device_seconds);
            }
        }

        // Sliding-window mask (Gemma 3): each token keeps itself and the
        // previous position. The full-sequence buffers are reused.
        {
            const int32_t sliding_window = 2;
            std::vector<float> expected_swa(expected_scores.size(), -1.0e30f);
            for (int64_t token = 0; token < tokens; ++token) {
                const int64_t absolute = start_position + token;
                const int64_t first =
                    std::max<int64_t>(0, absolute - sliding_window + 1);
                for (int64_t head = 0; head < n_heads; ++head) {
                    for (int64_t position = first; position <= absolute; ++position) {
                        float sum = 0.0f;
                        for (int64_t dim = 0; dim < head_dim; ++dim) {
                            sum += q[static_cast<size_t>(
                                         (token * n_heads + head) * head_dim + dim)] *
                                   k_cache[static_cast<size_t>((position * n_kv) * head_dim +
                                                               dim)];
                        }
                        expected_swa[static_cast<size_t>((token * n_heads + head) * sequence +
                                                         position)] = sum * scale;
                    }
                }
            }
            void * swa_scores_buffer =
                runtime.create_empty_buffer(expected_swa.size() * sizeof(float));
            const std::vector<KernelArg> swa_args = {
                KernelArg::buffer_arg(q_buffer), KernelArg::buffer_arg(k_buffer),
                KernelArg::buffer_arg(swa_scores_buffer),
                KernelArg::int_arg(static_cast<int32_t>(start_position)),
                KernelArg::int_arg(static_cast<int32_t>(n_heads)),
                KernelArg::int_arg(static_cast<int32_t>(n_kv)),
                KernelArg::int_arg(static_cast<int32_t>(head_dim)),
                KernelArg::float_arg(scale),
                KernelArg::int_arg(sliding_window),
                KernelArg::int_arg(static_cast<int32_t>(sequence)), KernelArg::buffer_arg(nullptr),
            KernelArg::int_arg(0), KernelArg::int_arg(0),
            KernelArg::int_arg(0)};
            runner.measure(scores_kernel,
                           {static_cast<size_t>(tokens), static_cast<size_t>(n_heads),
                            static_cast<size_t>(sequence)},
                           {}, swa_args, wall, device_seconds);
            Comparison swa_comparison;
            const auto actual_swa =
                read_float_buffer(runtime, swa_scores_buffer, expected_swa.size());
            for (size_t index = 0; index < actual_swa.size(); ++index) {
                const double difference = std::fabs(actual_swa[index] - expected_swa[index]);
                swa_comparison.max_abs = std::max(swa_comparison.max_abs, difference);
                swa_comparison.mean_abs += difference;
                swa_comparison.all_finite =
                    swa_comparison.all_finite && std::isfinite(actual_swa[index]);
            }
            swa_comparison.mean_abs /= static_cast<double>(actual_swa.size());
            runner.add("attention_scores_f32", "sliding window 2", swa_comparison, 1e-4,
                       wall, device_seconds);
        }
    }

    // SiLU * up (non-multiple n).
    {
        const int64_t n = 4093;
        auto gate = random_vector(static_cast<size_t>(n), 61);
        auto up = random_vector(static_cast<size_t>(n), 62);
        std::vector<float> expected(static_cast<size_t>(n));
        for (int64_t index = 0; index < n; ++index) {
            expected[static_cast<size_t>(index)] =
                silu(gate[static_cast<size_t>(index)]) * up[static_cast<size_t>(index)];
        }
        void * gate_buffer = runtime.create_buffer(gate.data(), gate.size() * sizeof(float));
        void * up_buffer = runtime.create_buffer(up.data(), up.size() * sizeof(float));
        void * out_buffer = runtime.create_empty_buffer(expected.size() * sizeof(float));
        void * kernel = runtime.kernel("silu_mul_f32");
        const std::vector<KernelArg> args = {
            KernelArg::buffer_arg(gate_buffer), KernelArg::buffer_arg(up_buffer),
            KernelArg::buffer_arg(out_buffer), KernelArg::int_arg(static_cast<int32_t>(n))};
        double wall = 0.0;
        double device_seconds = 0.0;
        runner.measure(kernel, {static_cast<size_t>(n)}, {}, args, wall, device_seconds);
        runner.add("silu_mul_f32", "4093",
                   compare(read_float_buffer(runtime, out_buffer, expected.size()), expected),
                   2e-4, wall, device_seconds);
    }

    // GeGLU (Gemma 3, gelu_pytorch_tanh) and final logit softcap.
    {
        const int64_t n = 4093;
        auto gate = random_vector(static_cast<size_t>(n), 71);
        auto up = random_vector(static_cast<size_t>(n), 72);
        std::vector<float> expected(static_cast<size_t>(n));
        for (int64_t index = 0; index < n; ++index) {
            const float value = gate[static_cast<size_t>(index)];
            const float cube = value * value * value;
            const float activated =
                0.5f * value *
                (1.0f + std::tanh(0.7978845608028654f * (value + 0.044715f * cube)));
            expected[static_cast<size_t>(index)] = activated * up[static_cast<size_t>(index)];
        }
        void * gate_buffer = runtime.create_buffer(gate.data(), gate.size() * sizeof(float));
        void * up_buffer = runtime.create_buffer(up.data(), up.size() * sizeof(float));
        void * out_buffer = runtime.create_empty_buffer(expected.size() * sizeof(float));
        void * kernel = runtime.kernel("gelu_mul_f32");
        const std::vector<KernelArg> args = {
            KernelArg::buffer_arg(gate_buffer), KernelArg::buffer_arg(up_buffer),
            KernelArg::buffer_arg(out_buffer), KernelArg::int_arg(static_cast<int32_t>(n))};
        double wall = 0.0;
        double device_seconds = 0.0;
        runner.measure(kernel, {static_cast<size_t>(n)}, {}, args, wall, device_seconds);
        runner.add("gelu_mul_f32", "4093",
                   compare(read_float_buffer(runtime, out_buffer, expected.size()), expected),
                   2e-4, wall, device_seconds);

        auto logits = random_vector(static_cast<size_t>(n), 73);
        const float cap = 30.0f;
        std::vector<float> softcapped = logits;
        for (float & value : softcapped) {
            value = std::tanh(value / cap) * cap;
        }
        void * logits_buffer =
            runtime.create_buffer(logits.data(), logits.size() * sizeof(float));
        void * softcap_kernel = runtime.kernel("softcap_f32");
        const std::vector<KernelArg> softcap_args = {
            KernelArg::buffer_arg(logits_buffer), KernelArg::float_arg(cap),
            KernelArg::int_arg(static_cast<int32_t>(n))};
        // softcap is in-place: measure() would apply it four times.
        runner.measure_once(softcap_kernel, {static_cast<size_t>(n)}, {}, softcap_args, wall,
                            device_seconds);
        runner.add("softcap_f32", "4093 cap 30",
                   compare(read_float_buffer(runtime, logits_buffer, softcapped.size()),
                           softcapped),
                   5e-3, wall, device_seconds);
    }

    std::optional<std::string> effective_sha = model_sha256;
    if (!model_path.empty() && !effective_sha) {
        effective_sha = sha256_file_hex(model_path);
    }
    GgufModel model(model_path, effective_sha, effective_sha.has_value());
    if (!model_path.empty()) {
        model.open();
    }

    if (!device.half_storage) {
        skipped.push_back("quantized matvec/embedding skipped: cl_khr_fp16 is not advertised");
    } else if (!model_path.empty()) {
        // Gate every quantisation that the GGUF actually uses. The kernel is
        // chosen by the tensor's declared type, never by the model name or a
        // hardcoded layer, so a mixed model cannot validate the wrong type.
        std::map<std::string, std::string> representative;
        for (const TensorInfo & info : model.tensors()) {
            if (info.shape.size() != 2 || fused_suffix(info.type_name).empty()) {
                continue;
            }
            representative.emplace(info.type_name, info.name);
        }
        auto quant_prefix = [](const std::string & type) -> std::string {
            const std::string suffix = fused_suffix(type);
            return "matvec_" + suffix;
        };
        auto run_quant_gate = [&](const std::string & type, const std::string & tensor_name) {
            const std::string prefix = quant_prefix(type);
            TensorSlice slice = load_slice(model, tensor_name, 32);
            auto vector = random_vector(static_cast<size_t>(slice.cols), 301);
            std::vector<float> expected;
            matvec(slice.reference, slice.rows, slice.cols, vector, expected);
            void * weights = runtime.create_buffer(slice.bytes.data(), slice.bytes.size());
            void * x = runtime.create_buffer(vector.data(), vector.size() * sizeof(float));
            void * out = runtime.create_empty_buffer(expected.size() * sizeof(float));
            void * kernel = runtime.kernel(prefix + "_f32");
            const std::vector<KernelArg> args = {
                KernelArg::buffer_arg(weights), KernelArg::buffer_arg(x),
                KernelArg::buffer_arg(out),
                KernelArg::int_arg(static_cast<int32_t>(slice.cols))};
            double wall = 0.0;
            double device_seconds = 0.0;
            runner.measure(kernel, {static_cast<size_t>(slice.rows)}, {}, args, wall,
                           device_seconds);
            runner.add(prefix + "_f32", "32x" + std::to_string(slice.cols),
                       compare(read_float_buffer(runtime, out, expected.size()), expected),
                       5e-3, wall, device_seconds);
            runner.results.back().tensor_name = tensor_name;
            runner.results.back().tensor_type = type;

            // Non-tiled batch kernel (one token per work item).
            {
                const int64_t tokens = 8;
                std::vector<float> input(static_cast<size_t>(tokens * slice.cols));
                for (int64_t token = 0; token < tokens; ++token) {
                    const auto row =
                        random_vector(static_cast<size_t>(slice.cols), 350 + token);
                    std::copy(row.begin(), row.end(), input.begin() + token * slice.cols);
                }
                std::vector<float> batch_expected(static_cast<size_t>(tokens * slice.rows));
                for (int64_t token = 0; token < tokens; ++token) {
                    std::vector<float> row;
                    matvec(slice.reference, slice.rows, slice.cols,
                           std::vector<float>(input.begin() + token * slice.cols,
                                              input.begin() + (token + 1) * slice.cols),
                           row);
                    std::copy(row.begin(), row.end(),
                              batch_expected.begin() + token * slice.rows);
                }
                void * batch_x =
                    runtime.create_buffer(input.data(), input.size() * sizeof(float));
                void * batch_out =
                    runtime.create_empty_buffer(batch_expected.size() * sizeof(float));
                void * batch_kernel = runtime.kernel(prefix + "_batch");
                const std::vector<KernelArg> batch_args = {
                    KernelArg::buffer_arg(weights), KernelArg::buffer_arg(batch_x),
                    KernelArg::buffer_arg(batch_out),
                    KernelArg::int_arg(static_cast<int32_t>(slice.cols)),
                    KernelArg::int_arg(0)};
                double batch_wall = 0.0;
                double batch_device = 0.0;
                runner.measure(batch_kernel,
                               {static_cast<size_t>(slice.rows),
                                static_cast<size_t>(tokens)},
                               {}, batch_args, batch_wall, batch_device);
                runner.add(prefix + "_batch", std::to_string(tokens) + "x32x" +
                                                  std::to_string(slice.cols),
                           compare(read_float_buffer(runtime, batch_out,
                                                     batch_expected.size()),
                                   batch_expected),
                           5e-3, batch_wall, batch_device);
                runner.results.back().tensor_name = tensor_name;
                runner.results.back().tensor_type = type;
            }

            // Token-tiled batch: 8 tokens and an edge of 3 tokens.
            for (int64_t tokens : {static_cast<int64_t>(8), static_cast<int64_t>(3)}) {
                std::vector<float> input(static_cast<size_t>(tokens * slice.cols));
                for (int64_t token = 0; token < tokens; ++token) {
                    const auto row =
                        random_vector(static_cast<size_t>(slice.cols), 400 + token);
                    std::copy(row.begin(), row.end(), input.begin() + token * slice.cols);
                }
                std::vector<float> batch_expected(static_cast<size_t>(tokens * slice.rows));
                for (int64_t token = 0; token < tokens; ++token) {
                    std::vector<float> row;
                    matvec(slice.reference, slice.rows, slice.cols,
                           std::vector<float>(input.begin() + token * slice.cols,
                                              input.begin() + (token + 1) * slice.cols),
                           row);
                    std::copy(row.begin(), row.end(),
                              batch_expected.begin() + token * slice.rows);
                }
                void * batch_x =
                    runtime.create_buffer(input.data(), input.size() * sizeof(float));
                void * batch_out =
                    runtime.create_empty_buffer(batch_expected.size() * sizeof(float));
                void * batch_kernel = runtime.kernel(prefix + "_batch_t8");
                const std::vector<KernelArg> batch_args = {
                    KernelArg::buffer_arg(weights), KernelArg::buffer_arg(batch_x),
                    KernelArg::buffer_arg(batch_out),
                    KernelArg::int_arg(static_cast<int32_t>(slice.cols)),
                    KernelArg::int_arg(0), KernelArg::int_arg(static_cast<int32_t>(tokens))};
                double batch_wall = 0.0;
                double batch_device = 0.0;
                runner.measure(batch_kernel,
                               {static_cast<size_t>(slice.rows),
                                static_cast<size_t>((tokens + 7) / 8)},
                               {}, batch_args, batch_wall, batch_device);
                runner.add(prefix + "_batch_t8_" + std::to_string(tokens),
                           std::to_string(tokens) + "x32x" + std::to_string(slice.cols),
                           compare(read_float_buffer(runtime, batch_out,
                                                     batch_expected.size()),
                                   batch_expected),
                           5e-3, batch_wall, batch_device);
                runner.results.back().tensor_name = tensor_name;
                runner.results.back().tensor_type = type;
            }

            // H4h vectorised Q6_K t8 prefill tile.
            if (type == "Q6_K") {
                const int64_t tokens = 8;
                std::vector<float> input(static_cast<size_t>(tokens * slice.cols));
                for (int64_t token = 0; token < tokens; ++token) {
                    const auto row =
                        random_vector(static_cast<size_t>(slice.cols), 400 + token);
                    std::copy(row.begin(), row.end(), input.begin() + token * slice.cols);
                }
                std::vector<float> expected_batch(static_cast<size_t>(tokens * slice.rows));
                for (int64_t token = 0; token < tokens; ++token) {
                    std::vector<float> row;
                    matvec(slice.reference, slice.rows, slice.cols,
                           std::vector<float>(input.begin() + token * slice.cols,
                                              input.begin() + (token + 1) * slice.cols),
                           row);
                    std::copy(row.begin(), row.end(),
                              expected_batch.begin() + token * slice.rows);
                }
                void * vec_x = runtime.create_buffer(input.data(), input.size() * sizeof(float));
                void * vec_out =
                    runtime.create_empty_buffer(expected_batch.size() * sizeof(float));
                void * vec_kernel = runtime.kernel(prefix + "_batch_t8_vec");
                const std::vector<KernelArg> vec_args = {
                    KernelArg::buffer_arg(weights), KernelArg::buffer_arg(vec_x),
                    KernelArg::buffer_arg(vec_out),
                    KernelArg::int_arg(static_cast<int32_t>(slice.cols)),
                    KernelArg::int_arg(0), KernelArg::int_arg(static_cast<int32_t>(tokens))};
                double vec_wall = 0.0;
                double vec_device = 0.0;
                runner.measure(vec_kernel,
                               {static_cast<size_t>(slice.rows), static_cast<size_t>(1)},
                               {}, vec_args, vec_wall, vec_device);
                runner.add(prefix + "_batch_t8_vec", "8x32x" + std::to_string(slice.cols),
                           compare(read_float_buffer(runtime, vec_out,
                                                     expected_batch.size()),
                                   expected_batch),
                           5e-3, vec_wall, vec_device);
                runner.results.back().tensor_name = tensor_name;
                runner.results.back().tensor_type = type;
            }

            // H4i vectorised Q4_K t8 prefill tile (8 and 3 tokens).
            if (type == "Q4_K") {
                for (int64_t tokens : {static_cast<int64_t>(8), static_cast<int64_t>(3)}) {
                    std::vector<float> input(static_cast<size_t>(tokens * slice.cols));
                    for (int64_t token = 0; token < tokens; ++token) {
                        const auto row =
                            random_vector(static_cast<size_t>(slice.cols), 400 + token);
                        std::copy(row.begin(), row.end(), input.begin() + token * slice.cols);
                    }
                    std::vector<float> expected_batch(static_cast<size_t>(tokens * slice.rows));
                    for (int64_t token = 0; token < tokens; ++token) {
                        std::vector<float> row;
                        matvec(slice.reference, slice.rows, slice.cols,
                               std::vector<float>(input.begin() + token * slice.cols,
                                                  input.begin() + (token + 1) * slice.cols),
                               row);
                        std::copy(row.begin(), row.end(),
                                  expected_batch.begin() + token * slice.rows);
                    }
                    void * vec_x =
                        runtime.create_buffer(input.data(), input.size() * sizeof(float));
                    void * vec_out =
                        runtime.create_empty_buffer(expected_batch.size() * sizeof(float));
                    void * vec_kernel = runtime.kernel(prefix + "_batch_t8_vec");
                    const std::vector<KernelArg> vec_args = {
                        KernelArg::buffer_arg(weights), KernelArg::buffer_arg(vec_x),
                        KernelArg::buffer_arg(vec_out),
                        KernelArg::int_arg(static_cast<int32_t>(slice.cols)),
                        KernelArg::int_arg(0),
                        KernelArg::int_arg(static_cast<int32_t>(tokens))};
                    double vec_wall = 0.0;
                    double vec_device = 0.0;
                    runner.measure(vec_kernel,
                                   {static_cast<size_t>(slice.rows),
                                    static_cast<size_t>((tokens + 7) / 8)},
                                   {}, vec_args, vec_wall, vec_device);
                    runner.add(prefix + "_batch_t8_vec_" + std::to_string(tokens),
                               std::to_string(tokens) + "x32x" + std::to_string(slice.cols),
                               compare(read_float_buffer(runtime, vec_out,
                                                         expected_batch.size()),
                                       expected_batch),
                               5e-3, vec_wall, vec_device);
                    runner.results.back().tensor_name = tensor_name;
                    runner.results.back().tensor_type = type;
                }
            }

            // H4c vectorised single-token decode GEMV, only implemented for the
            // two types it covers. Same reference vector as the f32 kernel.
            if (type == "Q4_K" || type == "Q6_K" || type == "Q8_0") {
                void * vec_out = runtime.create_empty_buffer(expected.size() * sizeof(float));
                void * vec_kernel = runtime.kernel(prefix + "_decode_vec");
                const std::vector<KernelArg> vec_args = {
                    KernelArg::buffer_arg(weights), KernelArg::buffer_arg(x),
                    KernelArg::buffer_arg(vec_out),
                    KernelArg::int_arg(static_cast<int32_t>(slice.cols))};
                double vec_wall = 0.0;
                double vec_device = 0.0;
                runner.measure(vec_kernel, {static_cast<size_t>(slice.rows)}, {}, vec_args,
                               vec_wall, vec_device);
                runner.add(prefix + "_decode_vec", "1x32x" + std::to_string(slice.cols),
                           compare(read_float_buffer(runtime, vec_out, expected.size()),
                                   expected),
                           5e-3, vec_wall, vec_device);
                runner.results.back().tensor_name = tensor_name;
                runner.results.back().tensor_type = type;
            }

            // H4d subgroup-per-row decode GEMV (eight lanes per row).
            if (subgroup8 && (type == "Q4_K" || type == "Q6_K" || type == "Q8_0")) {
                void * sg_out = runtime.create_empty_buffer(expected.size() * sizeof(float));
                void * sg_kernel = runtime.kernel(prefix + "_decode_sg8");
                const std::vector<KernelArg> sg_args = {
                    KernelArg::buffer_arg(weights), KernelArg::buffer_arg(x),
                    KernelArg::buffer_arg(sg_out),
                    KernelArg::int_arg(static_cast<int32_t>(slice.cols)),
                    KernelArg::int_arg(static_cast<int32_t>(slice.rows))};
                double sg_wall = 0.0;
                double sg_device = 0.0;
                runner.measure(sg_kernel, {static_cast<size_t>(slice.rows * 8)},
                               {static_cast<size_t>(8)}, sg_args, sg_wall, sg_device);
                runner.add(prefix + "_decode_sg8", "1x32x" + std::to_string(slice.cols),
                           compare(read_float_buffer(runtime, sg_out, expected.size()),
                                   expected),
                           5e-3, sg_wall, sg_device);
                runner.results.back().tensor_name = tensor_name;
                runner.results.back().tensor_type = type;
                if (intel_blocks && type == "Q4_K" && slice.rows % 2 == 0) {
                    const size_t rows = static_cast<size_t>(slice.rows);
                    const auto reference = read_float_buffer(runtime, sg_out, rows);
                    const auto buf = KernelArg::buffer_arg;
                    const auto cols = KernelArg::int_arg(static_cast<int32_t>(slice.cols));
                    void * paired = runtime.create_empty_buffer(rows * sizeof(float));
                    runner.measure(runtime.kernel("matvec_q4k_pair_sg8"), {rows / 2 * 8}, {8},
                                   {buf(weights), buf(x), buf(paired), cols}, sg_wall, sg_device);
                    runner.add("matvec_q4k_pair_sg8", tensor_name,
                               compare(read_float_buffer(runtime, paired, rows), reference),
                               1e-5, sg_wall, sg_device);


                    // Offset the up projection by one row so swapping gate and up fails.
                    const size_t stride = slice.bytes.size() / rows;
                    void * up = runtime.create_buffer(slice.bytes.data() + stride,
                                                      slice.bytes.size() - stride);
                    std::vector<float> activated(rows - 1);
                    for (size_t r = 0; r < rows - 1; ++r) {
                        const float g = reference[r];
                        activated[r] = (g / (1.0f + std::exp(-g))) * reference[r + 1];
                    }
                    runner.measure(runtime.kernel("swiglu_q4k_pair_sg8"), {(rows - 1) * 8}, {8},
                                   {buf(weights), buf(up), buf(x), buf(paired), cols},
                                   sg_wall, sg_device);
                    runner.add("swiglu_q4k_pair_sg8", tensor_name,
                               compare(read_float_buffer(runtime, paired, rows - 1), activated),
                               1e-4, sg_wall, sg_device);
                    runner.measure(runtime.kernel("swiglu_q4k_quad_sg8"),
                                   {((rows - 1 + 1) / 2) * 8}, {8},
                                   {buf(weights), buf(up), buf(x), buf(paired), cols,
                                    KernelArg::int_arg(static_cast<int32_t>(rows - 1)),
                                    KernelArg::int_arg(0)},
                                   sg_wall, sg_device);
                    runner.add("swiglu_q4k_quad_sg8", tensor_name,
                               compare(read_float_buffer(runtime, paired, rows - 1), activated),
                               1e-4, sg_wall, sg_device);
                    // Rotate the rows for the up projection, including the wraparound.
                    auto rotated = slice.bytes;
                    std::rotate(rotated.begin(), rotated.begin() + stride, rotated.end());
                    const auto packed = smollm3::interleave_q4(
                        slice.bytes.data(), rotated.data(), rows, slice.cols / 256);
                    const auto gu = buf(runtime.create_buffer(packed.data(), packed.size()));
                    const float g = reference.back();
                    activated.push_back((g / (1.0f + std::exp(-g))) * reference[0]);
                    runner.measure(runtime.kernel("swiglu_q4k_quad_sg8"), {rows / 2 * 8}, {8},
                                   {gu, gu, buf(x), buf(paired), cols,
                                    KernelArg::int_arg(static_cast<int32_t>(rows)),
                                    KernelArg::int_arg(1)}, sg_wall, sg_device);
                    runner.add("swiglu_q4k_interleaved", tensor_name,
                               compare(read_float_buffer(runtime, paired, rows), activated),
                               1e-4, sg_wall, sg_device);
                    if (rows % 8 == 0) {
                        // Split one reference into three distinct projections, Q twice K/V.
                        const int kv = static_cast<int>(rows / 4);
                        void * wk = runtime.create_buffer(slice.bytes.data() + 2 * kv * stride,
                                                          kv * stride);
                        void * wv = runtime.create_buffer(slice.bytes.data() + 3 * kv * stride,
                                                          kv * stride);
                        void * k = runtime.create_empty_buffer(kv * sizeof(float));
                        void * v = runtime.create_empty_buffer(kv * sizeof(float));
                        runner.measure(runtime.kernel("qkv_q4k_pair_sg8"), {rows / 2 * 8}, {8},
                                       {buf(weights), buf(wk), buf(wv), buf(x), buf(paired),
                                        buf(k), buf(v), cols, KernelArg::int_arg(2 * kv),
                                        KernelArg::int_arg(kv)}, sg_wall, sg_device);
                        auto qkv = read_float_buffer(runtime, paired, 2 * kv);
                        for (void * part : {k, v}) {
                            const auto data = read_float_buffer(runtime, part, kv);
                            qkv.insert(qkv.end(), data.begin(), data.end());
                        }
                        runner.add("qkv_q4k_pair_sg8", tensor_name, compare(qkv, reference),
                                   1e-5, sg_wall, sg_device);
                        runner.measure(runtime.kernel("qk_q4k_pair_sg8"),
                                       {static_cast<size_t>(3 * kv / 2 * 8)}, {8},
                                       {buf(weights), buf(wk), buf(x), buf(paired), buf(k),
                                        cols, KernelArg::int_arg(2 * kv),
                                        KernelArg::int_arg(kv)}, sg_wall, sg_device);
                        auto qk = read_float_buffer(runtime, paired, 2 * kv);
                        const auto k_data = read_float_buffer(runtime, k, kv);
                        qk.insert(qk.end(), k_data.begin(), k_data.end());
                        std::vector<float> qk_reference(reference.begin(),
                                                       reference.begin() + 3 * kv);
                        runner.add("qk_q4k_pair_sg8", tensor_name,
                                   compare(qk, qk_reference), 1e-5, sg_wall, sg_device);
                    }
                }
            }

            // Prefill t8 tile (eight tokens, two rows per subgroup). This is
            // the default multi-token prefill path for Q4_K/Q6_K when subgroup
            // dispatch is enabled, so it needs its own numerical gate.
            if (subgroup8 && (type == "Q4_K" || type == "Q6_K")) {
                const int64_t tokens = 16;
                std::vector<float> t8_input(static_cast<size_t>(tokens * slice.cols));
                for (int64_t token = 0; token < tokens; ++token) {
                    const auto row = random_vector(static_cast<size_t>(slice.cols),
                                                   550 + token);
                    std::copy(row.begin(), row.end(),
                              t8_input.begin() + token * slice.cols);
                }
                std::vector<float> t8_expected(static_cast<size_t>(tokens * slice.rows));
                for (int64_t token = 0; token < tokens; ++token) {
                    std::vector<float> row;
                    matvec(slice.reference, slice.rows, slice.cols,
                           std::vector<float>(t8_input.begin() + token * slice.cols,
                                              t8_input.begin() + (token + 1) * slice.cols),
                           row);
                    std::copy(row.begin(), row.end(),
                              t8_expected.begin() + token * slice.rows);
                }
                void * t8_x = runtime.create_buffer(t8_input.data(),
                                                    t8_input.size() * sizeof(float));
                void * t8_out =
                    runtime.create_empty_buffer(t8_expected.size() * sizeof(float));
                void * t8_kernel = runtime.kernel(prefix + "_decode_sg8_batch_t8_r2");
                const std::vector<KernelArg> t8_args = {
                    KernelArg::buffer_arg(weights), KernelArg::buffer_arg(t8_x),
                    KernelArg::buffer_arg(t8_out),
                    KernelArg::int_arg(static_cast<int32_t>(slice.cols)),
                    KernelArg::int_arg(static_cast<int32_t>(slice.rows)),
                    KernelArg::int_arg(0), KernelArg::int_arg(0), KernelArg::int_arg(0)};
                const size_t t8_group = static_cast<size_t>((slice.rows + 1) / 2) * 8;
                double t8_wall = 0.0;
                double t8_device = 0.0;
                runner.measure(t8_kernel, {t8_group, 2}, {8, 1}, t8_args,
                               t8_wall, t8_device);
                runner.add(prefix + "_decode_sg8_batch_t8_r2",
                           "16x32x" + std::to_string(slice.cols),
                           compare(read_float_buffer(runtime, t8_out, t8_expected.size()),
                                   t8_expected),
                           5e-3, t8_wall, t8_device);
                runner.results.back().tensor_name = tensor_name;
                runner.results.back().tensor_type = type;
                if (intel_blocks && slice.rows % 32 == 0) {
                    const bool q4 = type == "Q4_K";
                    const auto data = q4
                        ? smollm3::interleave_q4(slice.bytes.data(), slice.bytes.data(),
                                                 slice.rows, slice.cols / 256)
                        : smollm3::pack_q6(slice.bytes.data(), slice.bytes.size());
                    const auto packed = KernelArg::buffer_arg(runtime.create_buffer(data.data(), data.size()));
                    for (int n : {2, 4, 8}) {
                        const int group = n == 2 ? 1 : (n == 4 && q4 ? 4 : 2);
                        const std::string tail = n == 2 ? "t2" : n == 8 ? "t8_r2" :
                                                 (q4 ? "t4_r4" : "t4_r2");
                        const auto kernel = runtime.kernel(prefix + "_decode_sg8_batch_" + tail);
                        auto args = t8_args;
                        if (n == 2) args.resize(6);
                        const size_t size = static_cast<size_t>(n * slice.rows);
                        const size_t global = static_cast<size_t>(slice.rows / group * 8);
                        runtime.run(kernel, {global}, {8}, args);
                        const auto reference = read_float_buffer(runtime, t8_out, size);
                        args[0] = packed;
                        args.back() = KernelArg::int_arg(q4 ? 2 : 1);
                        runner.measure(kernel, {global}, {8}, args, t8_wall, t8_device);
                        runner.add(prefix + "_packed_" + tail, tensor_name,
                                   compare(read_float_buffer(runtime, t8_out, size), reference),
                                   1e-5, t8_wall, t8_device);
                    }
                }
            }

            // ILP decode variants: one accumulator per sub-block so the
            // arithmetic does not serialise on a single `sum`.
            if (subgroup8 && (type == "Q4_K" || type == "Q6_K")) {
                void * ilp_out =
                    runtime.create_empty_buffer(expected.size() * sizeof(float));
                void * ilp_kernel = runtime.kernel(prefix + "_decode_sg8_ilp");
                const std::vector<KernelArg> ilp_args = {
                    KernelArg::buffer_arg(weights), KernelArg::buffer_arg(x),
                    KernelArg::buffer_arg(ilp_out),
                    KernelArg::int_arg(static_cast<int32_t>(slice.cols)),
                    KernelArg::int_arg(static_cast<int32_t>(slice.rows))};
                double ilp_wall = 0.0;
                double ilp_device = 0.0;
                runner.measure(ilp_kernel, {static_cast<size_t>(slice.rows * 8)},
                               {static_cast<size_t>(8)}, ilp_args, ilp_wall, ilp_device);
                runner.add(prefix + "_decode_sg8_ilp",
                           "1x32x" + std::to_string(slice.cols),
                           compare(read_float_buffer(runtime, ilp_out, expected.size()),
                                   expected),
                           5e-3, ilp_wall, ilp_device);
                runner.results.back().tensor_name = tensor_name;
                runner.results.back().tensor_type = type;
            }

            // Opt-in SG16 decode candidate, only for Q6_K and when the device
            // advertises a sixteen-lane subgroup.
            if (type == "Q6_K" &&
                std::find(device.subgroup_sizes.begin(), device.subgroup_sizes.end(),
                          16u) != device.subgroup_sizes.end() &&
                device.extensions.find("cl_intel_required_subgroup_size") !=
                    std::string::npos) {
                void * sg16_out =
                    runtime.create_empty_buffer(expected.size() * sizeof(float));
                void * sg16_kernel = runtime.kernel(prefix + "_decode_sg16");
                const std::vector<KernelArg> sg16_args = {
                    KernelArg::buffer_arg(weights), KernelArg::buffer_arg(x),
                    KernelArg::buffer_arg(sg16_out),
                    KernelArg::int_arg(static_cast<int32_t>(slice.cols)),
                    KernelArg::int_arg(static_cast<int32_t>(slice.rows))};
                double sg16_wall = 0.0;
                double sg16_device = 0.0;
                runner.measure(sg16_kernel, {static_cast<size_t>(slice.rows * 16)},
                               {static_cast<size_t>(16)}, sg16_args, sg16_wall,
                               sg16_device);
                runner.add(prefix + "_decode_sg16", "1x32x" +
                                                       std::to_string(slice.cols),
                           compare(read_float_buffer(runtime, sg16_out, expected.size()),
                                   expected),
                           5e-3, sg16_wall, sg16_device);
                runner.results.back().tensor_name = tensor_name;
                runner.results.back().tensor_type = type;
                if (intel_blocks) {
                    void * block_out = runtime.create_empty_buffer(expected.size() * sizeof(float));
                    // Reinterpret a prefix of the same complete blocks as narrower
                    // rows too. An odd block count flips alignment on every row,
                    // as in SmolLM3's 43-block down projection.
                    for (int trim : {0, 256}) {
                        if (slice.cols <= trim) continue;
                        auto block_args = sg16_args;
                        block_args[3] = KernelArg::int_arg(static_cast<int32_t>(slice.cols - trim));
                        if (trim) {
                            runtime.run(sg16_kernel, {expected.size() * 16}, {16}, block_args);
                        }
                        const auto reference = read_float_buffer(runtime, sg16_out, expected.size());
                        block_args[2] = KernelArg::buffer_arg(block_out);
                        block_args.push_back(KernelArg::int_arg(0));
                        runner.measure(runtime.kernel("matvec_q6k_block_sg16"),
                                       {expected.size() * 16}, {16}, block_args,
                                       sg16_wall, sg16_device);
                        runner.add("matvec_q6k_block_sg16", tensor_name + " cols=" +
                                       std::to_string(slice.cols - trim),
                                   compare(read_float_buffer(runtime, block_out, expected.size()),
                                           reference), 1e-5, sg16_wall, sg16_device);
                        const size_t bytes = slice.rows * ((slice.cols - trim) / 256) * 210;
                        if (bytes % (32 * 210) == 0) {
                            const auto data = smollm3::pack_q6(slice.bytes.data(), bytes);
                            block_args[0] = KernelArg::buffer_arg(runtime.create_buffer(data.data(), bytes));
                            block_args.back() = KernelArg::int_arg(1);
                            runner.measure(runtime.kernel("matvec_q6k_block_sg16"),
                                           {expected.size() * 16}, {16}, block_args,
                                           sg16_wall, sg16_device);
                            runner.add("matvec_q6k_packed_sg16", std::to_string(slice.cols - trim),
                                       compare(read_float_buffer(runtime, block_out, expected.size()),
                                               reference), 1e-5, sg16_wall, sg16_device);
                        }
                    }
                }
            }

            // Embedding gather for this type, using the first two rows of the
            // representative tensor as a stand-in vocabulary. The kernel only
            // depends on the quantisation and the row width, so this covers
            // types such as Q5_1 whose token_embd may be Q8_0 in a mixed GGUF.
            {
                const int64_t n_embd = slice.cols;
                const uint64_t row_bytes =
                    slice.bytes.size() / static_cast<uint64_t>(slice.rows);
                const std::vector<int32_t> tokens = {0, 1};
                std::vector<float> expected(static_cast<size_t>(2 * n_embd));
                for (size_t index = 0; index < tokens.size(); ++index) {
                    const auto begin = slice.bytes.begin() +
                                       static_cast<int64_t>(tokens[index] * row_bytes);
                    const std::vector<uint8_t> row(
                        begin, begin + static_cast<int64_t>(row_bytes));
                    const auto values = dequantize_tensor(
                        row, type, {static_cast<uint64_t>(n_embd), 1});
                    std::copy(values.begin(), values.end(),
                              expected.begin() + static_cast<int64_t>(index) * n_embd);
                }
                void * weights =
                    runtime.create_buffer(slice.bytes.data(), slice.bytes.size());
                void * token_buffer =
                    runtime.create_buffer(tokens.data(), tokens.size() * sizeof(int32_t));
                void * out = runtime.create_empty_buffer(expected.size() * sizeof(float));
                const std::string kernel_name = "embedding_" + fused_suffix(type) + "_f32";
                void * kernel = runtime.kernel(kernel_name);
                std::vector<KernelArg> args = {
                    KernelArg::buffer_arg(weights), KernelArg::buffer_arg(token_buffer),
                    KernelArg::buffer_arg(out),
                    KernelArg::int_arg(static_cast<int32_t>(n_embd))};
                if (type == "Q6_K") args.push_back(KernelArg::int_arg(0));
                const int64_t block =
                    (type == "Q4_K" || type == "Q6_K") ? 256 : 32;
                double wall = 0.0;
                double device_seconds = 0.0;
                runner.measure(kernel,
                               {static_cast<size_t>(tokens.size()),
                                static_cast<size_t>(n_embd / block)},
                               {}, args, wall, device_seconds);
                runner.add(kernel_name, "2 tokens x " + std::to_string(n_embd),
                           compare(read_float_buffer(runtime, out, expected.size()), expected),
                           5e-3, wall, device_seconds);
                runner.results.back().tensor_name = tensor_name;
                runner.results.back().tensor_type = type;
            }
        };
        for (const auto & entry : representative) {
            run_quant_gate(entry.first, entry.second);
        }
        if (representative.empty()) {
            skipped.push_back("quantized matvec checks skipped: no supported matrix type found");
        }

        // Fused Q/K/V and SwiGLU gates. They require the three tensors to share
        // one quantisation, which is the condition the model path uses to pick
        // the fused dispatches. If no layer qualifies the check is skipped with
        // an explicit reason, never silently assumed.
        auto matrix_type = [&](const std::string & name) -> std::string {
            return model.has_tensor(name) ? model.tensor(name).type_name : std::string();
        };
        std::string qkv_layer;
        for (int64_t layer = 0; layer < 1024; ++layer) {
            const std::string prefix = "blk." + std::to_string(layer) + ".";
            if (!model.has_tensor(prefix + "attn_q.weight")) {
                break;
            }
            const std::string tq = matrix_type(prefix + "attn_q.weight");
            if (tq == matrix_type(prefix + "attn_k.weight") &&
                tq == matrix_type(prefix + "attn_v.weight") && !fused_suffix(tq).empty()) {
                qkv_layer = prefix;
                break;
            }
        }
        if (!qkv_layer.empty()) {
            const std::string type = matrix_type(qkv_layer + "attn_q.weight");
            TensorSlice q = load_slice(model, qkv_layer + "attn_q.weight", 32);
            TensorSlice k = load_slice(model, qkv_layer + "attn_k.weight", 16);
            TensorSlice v = load_slice(model, qkv_layer + "attn_v.weight", 16);
            void * q_weights = runtime.create_buffer(q.bytes.data(), q.bytes.size());
            void * k_weights = runtime.create_buffer(k.bytes.data(), k.bytes.size());
            void * v_weights = runtime.create_buffer(v.bytes.data(), v.bytes.size());
            const std::string kernel_name =
                "matvec_qkv_" + fused_suffix(type) + "_batch_t8";
            void * kernel = runtime.kernel(kernel_name);
            for (int64_t tokens : {static_cast<int64_t>(8), static_cast<int64_t>(3)}) {
                std::vector<float> input(static_cast<size_t>(tokens * q.cols));
                for (int64_t token = 0; token < tokens; ++token) {
                    const auto row = random_vector(static_cast<size_t>(q.cols), 500 + token);
                    std::copy(row.begin(), row.end(), input.begin() + token * q.cols);
                }
                auto reference = [&](const TensorSlice & slice, std::vector<float> & out) {
                    out.resize(static_cast<size_t>(tokens * slice.rows));
                    for (int64_t token = 0; token < tokens; ++token) {
                        std::vector<float> row;
                        matvec(slice.reference, slice.rows, slice.cols,
                               std::vector<float>(input.begin() + token * slice.cols,
                                                  input.begin() + (token + 1) * slice.cols),
                               row);
                        std::copy(row.begin(), row.end(),
                                  out.begin() + token * slice.rows);
                    }
                };
                std::vector<float> expected;
                std::vector<float> chunk;
                reference(q, chunk);
                expected.insert(expected.end(), chunk.begin(), chunk.end());
                reference(k, chunk);
                expected.insert(expected.end(), chunk.begin(), chunk.end());
                reference(v, chunk);
                expected.insert(expected.end(), chunk.begin(), chunk.end());

                void * x_buffer =
                    runtime.create_buffer(input.data(), input.size() * sizeof(float));
                void * q_out =
                    runtime.create_empty_buffer(static_cast<size_t>(tokens * q.rows) *
                                                sizeof(float));
                void * k_out =
                    runtime.create_empty_buffer(static_cast<size_t>(tokens * k.rows) *
                                                sizeof(float));
                void * v_out =
                    runtime.create_empty_buffer(static_cast<size_t>(tokens * v.rows) *
                                                sizeof(float));
                const std::vector<KernelArg> args = {
                    KernelArg::buffer_arg(q_weights), KernelArg::buffer_arg(k_weights),
                    KernelArg::buffer_arg(v_weights), KernelArg::buffer_arg(x_buffer),
                    KernelArg::buffer_arg(q_out), KernelArg::buffer_arg(k_out),
                    KernelArg::buffer_arg(v_out),
                    KernelArg::int_arg(static_cast<int32_t>(q.cols)),
                    KernelArg::int_arg(static_cast<int32_t>(q.rows)),
                    KernelArg::int_arg(static_cast<int32_t>(k.rows)), KernelArg::int_arg(0),
                    KernelArg::int_arg(static_cast<int32_t>(tokens))};
                double wall = 0.0;
                double device_seconds = 0.0;
                runner.measure(kernel,
                               {static_cast<size_t>(q.rows + k.rows + v.rows),
                                static_cast<size_t>((tokens + 7) / 8)},
                               {}, args, wall, device_seconds);
                std::vector<float> actual;
                chunk = read_float_buffer(runtime, q_out, static_cast<size_t>(tokens * q.rows));
                actual.insert(actual.end(), chunk.begin(), chunk.end());
                chunk = read_float_buffer(runtime, k_out, static_cast<size_t>(tokens * k.rows));
                actual.insert(actual.end(), chunk.begin(), chunk.end());
                chunk = read_float_buffer(runtime, v_out, static_cast<size_t>(tokens * v.rows));
                actual.insert(actual.end(), chunk.begin(), chunk.end());
                runner.add(kernel_name + "_" + std::to_string(tokens),
                           std::to_string(tokens) + "x(q" + std::to_string(q.rows) + " k" +
                               std::to_string(k.rows) + " v" + std::to_string(v.rows) + ")x" +
                               std::to_string(q.cols),
                           compare(actual, expected), 5e-3, wall, device_seconds);
                runner.results.back().tensor_name = qkv_layer + "attn_{q,k,v}.weight";
                runner.results.back().tensor_type = type;
            }
        } else {
            skipped.push_back(
                "fused QKV checks skipped: no layer has Q/K/V with the same quantisation");
        }

        std::string mlp_layer;
        for (int64_t layer = 0; layer < 1024; ++layer) {
            const std::string prefix = "blk." + std::to_string(layer) + ".";
            if (!model.has_tensor(prefix + "ffn_gate.weight")) {
                break;
            }
            const std::string type = matrix_type(prefix + "ffn_gate.weight");
            if (type == matrix_type(prefix + "ffn_up.weight") && !fused_suffix(type).empty()) {
                mlp_layer = prefix;
                break;
            }
        }
        if (!mlp_layer.empty()) {
            const std::string type = matrix_type(mlp_layer + "ffn_gate.weight");
            TensorSlice gate = load_slice(model, mlp_layer + "ffn_gate.weight", 32);
            TensorSlice up = load_slice(model, mlp_layer + "ffn_up.weight", 32);
            void * gate_weights = runtime.create_buffer(gate.bytes.data(), gate.bytes.size());
            void * up_weights = runtime.create_buffer(up.bytes.data(), up.bytes.size());
            const std::string kernel_name =
                "matvec_swiglu_" + fused_suffix(type) + "_batch_t8";
            void * kernel = runtime.kernel(kernel_name);
            for (int64_t tokens : {static_cast<int64_t>(8), static_cast<int64_t>(3)}) {
                std::vector<float> input(static_cast<size_t>(tokens * gate.cols));
                for (int64_t token = 0; token < tokens; ++token) {
                    const auto row = random_vector(static_cast<size_t>(gate.cols), 600 + token);
                    std::copy(row.begin(), row.end(), input.begin() + token * gate.cols);
                }
                std::vector<float> gate_expected(static_cast<size_t>(tokens * gate.rows));
                std::vector<float> up_expected(static_cast<size_t>(tokens * up.rows));
                for (int64_t token = 0; token < tokens; ++token) {
                    const std::vector<float> row(input.begin() + token * gate.cols,
                                                 input.begin() + (token + 1) * gate.cols);
                    std::vector<float> values;
                    matvec(gate.reference, gate.rows, gate.cols, row, values);
                    std::copy(values.begin(), values.end(),
                              gate_expected.begin() + token * gate.rows);
                    matvec(up.reference, up.rows, up.cols, row, values);
                    std::copy(values.begin(), values.end(),
                              up_expected.begin() + token * up.rows);
                }
                std::vector<float> expected(static_cast<size_t>(tokens * gate.rows));
                for (size_t index = 0; index < expected.size(); ++index) {
                    const float value = gate_expected[index];
                    expected[index] = (value / (1.0f + std::exp(-value))) * up_expected[index];
                }
                void * x_buffer =
                    runtime.create_buffer(input.data(), input.size() * sizeof(float));
                void * out =
                    runtime.create_empty_buffer(expected.size() * sizeof(float));
                const std::vector<KernelArg> args = {
                    KernelArg::buffer_arg(gate_weights), KernelArg::buffer_arg(up_weights),
                    KernelArg::buffer_arg(x_buffer), KernelArg::buffer_arg(out),
                    KernelArg::int_arg(static_cast<int32_t>(gate.cols)),
                    KernelArg::int_arg(static_cast<int32_t>(gate.rows)), KernelArg::int_arg(0),
                    KernelArg::int_arg(static_cast<int32_t>(tokens))};
                double wall = 0.0;
                double device_seconds = 0.0;
                runner.measure(kernel,
                               {static_cast<size_t>(gate.rows),
                                static_cast<size_t>((tokens + 7) / 8)},
                               {}, args, wall, device_seconds);
                runner.add(kernel_name + "_" + std::to_string(tokens),
                           std::to_string(tokens) + "x" + std::to_string(gate.rows) + "x" +
                               std::to_string(gate.cols),
                           compare(read_float_buffer(runtime, out, expected.size()), expected),
                           5e-3, wall, device_seconds);
                runner.results.back().tensor_name = mlp_layer + "ffn_{gate,up}.weight";
                runner.results.back().tensor_type = type;
            }
        } else {
            skipped.push_back(
                "fused SwiGLU checks skipped: no layer has gate/up with the same quantisation");
        }
    } else {
        skipped.push_back("quantized checks skipped: no --model was provided");
    }

    // MoE expert kernels: use the real 3D expert tensors and a non-zero expert
    // offset so the slice arithmetic is covered, not just a 2D copy.
    if (!model_path.empty() && model.has_tensor("blk.0.ffn_gate_exps.weight") &&
        device.half_storage && subgroup8) {
        std::map<std::string, std::vector<uint8_t>> moe_bytes;
        auto expert_check = [&](const std::string & tensor_name, int64_t expert,
                                const std::string & kernel_name) {
            const TensorInfo & info = model.tensor(tensor_name);
            if (info.shape.size() != 3) {
                return;
            }
            const int64_t cols = static_cast<int64_t>(info.shape[0]);
            const int64_t rows = static_cast<int64_t>(info.shape[1]);
            const int64_t block_bytes = info.type_name == "Q6_K"   ? 210
                                        : info.type_name == "Q4_K" ? 144
                                                                   : 0;
            if (block_bytes == 0 || cols % 256 != 0) {
                return;
            }
            const uint64_t row_bytes =
                static_cast<uint64_t>(cols / 256) * static_cast<uint64_t>(block_bytes);
            const uint64_t expert_bytes = row_bytes * static_cast<uint64_t>(rows);
            auto cached = moe_bytes.find(tensor_name);
            if (cached == moe_bytes.end()) {
                cached = moe_bytes.emplace(tensor_name, model.tensor_bytes(tensor_name)).first;
            }
            const std::vector<uint8_t> & all = cached->second;
            if (static_cast<uint64_t>(expert + 1) * expert_bytes > all.size()) {
                return;
            }
            std::vector<uint8_t> slice(
                all.begin() + static_cast<std::ptrdiff_t>(expert * expert_bytes),
                all.begin() + static_cast<std::ptrdiff_t>((expert + 1) * expert_bytes));
            const std::vector<float> reference = dequantize_tensor(
                slice, info.type_name,
                {static_cast<uint64_t>(cols), static_cast<uint64_t>(rows)});
            const auto vector = random_vector(static_cast<size_t>(cols), 900 + expert);
            std::vector<float> expected;
            matvec(reference, rows, cols, vector, expected);
            void * weights = runtime.create_buffer(all.data(), all.size());
            void * x = runtime.create_buffer(vector.data(), vector.size() * sizeof(float));
            void * out = runtime.create_empty_buffer(expected.size() * sizeof(float));
            void * kernel = runtime.kernel(kernel_name);
            const std::vector<KernelArg> args = {
                KernelArg::buffer_arg(weights), KernelArg::buffer_arg(x),
                KernelArg::buffer_arg(out),
                KernelArg::int_arg(static_cast<int32_t>(cols)),
                KernelArg::int_arg(static_cast<int32_t>(expert * expert_bytes))};
            double wall = 0.0;
            double device_seconds = 0.0;
            runner.measure(kernel, {static_cast<size_t>(rows * 8)},
                           {static_cast<size_t>(8)}, args, wall, device_seconds);
            runner.add(kernel_name + "_e" + std::to_string(expert),
                       std::to_string(rows) + "x" + std::to_string(cols) + "x" +
                           std::to_string(info.shape[2]),
                       compare(read_float_buffer(runtime, out, expected.size()), expected),
                       5e-3, wall, device_seconds);
            runner.results.back().tensor_name = tensor_name;
            runner.results.back().tensor_type = info.type_name;
        };
        const TensorInfo & gate = model.tensor("blk.0.ffn_gate_exps.weight");
        for (int64_t expert = 0; expert < gate.shape[2]; ++expert) {
            expert_check("blk.0.ffn_gate_exps.weight", expert, "matvec_q4k_expert_sg8");
        }
        const TensorInfo & down = model.tensor("blk.0.ffn_down_exps.weight");
        const std::string down_kernel = down.type_name == "Q4_K"
                                            ? "matvec_q4k_expert_sg8"
                                            : "matvec_q6k_expert_sg8";
        for (int64_t expert = 0; expert < down.shape[2]; ++expert) {
            expert_check("blk.0.ffn_down_exps.weight", expert, down_kernel);
        }
        if (model.has_tensor("blk.4.ffn_down_exps.weight")) {
            const TensorInfo & down4 = model.tensor("blk.4.ffn_down_exps.weight");
            const std::string kernel4 = down4.type_name == "Q4_K"
                                            ? "matvec_q4k_expert_sg8"
                                            : "matvec_q6k_expert_sg8";
            for (int64_t expert : {static_cast<int64_t>(0), static_cast<int64_t>(1),
                                   static_cast<int64_t>(20), static_cast<int64_t>(39)}) {
                expert_check("blk.4.ffn_down_exps.weight", expert, kernel4);
            }
        }
    }

    if (!model_path.empty() && model.has_tensor("blk.0.ffn_gate_exps.weight") &&
        device.half_storage && subgroup8) {
        auto batch_check = [&](const std::string & tensor_name, const std::string & kernel_name,
                               int64_t x_stride) {
            const TensorInfo & info = model.tensor(tensor_name);
            if (info.shape.size() != 3) {
                return;
            }
            const int64_t cols = static_cast<int64_t>(info.shape[0]);
            const int64_t rows = static_cast<int64_t>(info.shape[1]);
            const int64_t experts = static_cast<int64_t>(info.shape[2]);
            const int64_t block_bytes = info.type_name == "Q6_K"   ? 210
                                        : info.type_name == "Q4_K" ? 144
                                                                   : 0;
            if (block_bytes == 0 || cols % 256 != 0) {
                return;
            }
            const int64_t used = std::min<int64_t>(8, experts);
            const uint64_t row_bytes =
                static_cast<uint64_t>(cols / 256) * static_cast<uint64_t>(block_bytes);
            const uint64_t expert_bytes = row_bytes * static_cast<uint64_t>(rows);
            const std::vector<uint8_t> all = model.tensor_bytes(tensor_name);
            std::vector<int32_t> ids(static_cast<size_t>(used));
            std::iota(ids.begin(), ids.end(), 0);
            std::vector<float> input(static_cast<size_t>(x_stride == 0 ? cols : used * cols));
            for (size_t index = 0; index < input.size(); ++index) {
                input[index] = static_cast<float>(static_cast<int>(index % 17) - 8) / 8.0f;
            }
            std::vector<float> expected(static_cast<size_t>(used * rows));
            for (int64_t expert = 0; expert < used; ++expert) {
                std::vector<uint8_t> slice(
                    all.begin() + static_cast<std::ptrdiff_t>(expert * expert_bytes),
                    all.begin() + static_cast<std::ptrdiff_t>((expert + 1) * expert_bytes));
                const std::vector<float> reference = dequantize_tensor(
                    slice, info.type_name,
                    {static_cast<uint64_t>(cols), static_cast<uint64_t>(rows)});
                std::vector<float> vector(static_cast<size_t>(cols));
                const size_t base = static_cast<size_t>(x_stride == 0 ? 0 : expert * cols);
                std::copy(input.begin() + static_cast<std::ptrdiff_t>(base),
                          input.begin() + static_cast<std::ptrdiff_t>(base + cols),
                          vector.begin());
                std::vector<float> row;
                matvec(reference, rows, cols, vector, row);
                std::copy(row.begin(), row.end(),
                          expected.begin() + static_cast<std::ptrdiff_t>(expert * rows));
            }
            void * weights = runtime.create_buffer(all.data(), all.size());
            void * x = runtime.create_buffer(input.data(), input.size() * sizeof(float));
            void * out = runtime.create_empty_buffer(expected.size() * sizeof(float));
            void * id_buffer = runtime.create_buffer(ids.data(), ids.size() * sizeof(int32_t));
            void * kernel = runtime.kernel(kernel_name);
            const std::vector<KernelArg> args = {
                KernelArg::buffer_arg(weights), KernelArg::buffer_arg(x),
                KernelArg::buffer_arg(out),
                KernelArg::int_arg(static_cast<int32_t>(cols)),
                KernelArg::buffer_arg(id_buffer),
                KernelArg::int_arg(static_cast<int32_t>(expert_bytes)),
                KernelArg::int_arg(static_cast<int32_t>(x_stride))};
            double wall = 0.0;
            double device_seconds = 0.0;
            runner.measure(kernel,
                           {static_cast<size_t>(rows * 8), static_cast<size_t>(used)},
                           {static_cast<size_t>(8), static_cast<size_t>(1)}, args, wall,
                           device_seconds);
            runner.add(kernel_name, std::to_string(used) + "x" + std::to_string(rows) + "x" +
                                        std::to_string(cols),
                       compare(read_float_buffer(runtime, out, expected.size()), expected),
                       5e-3, wall, device_seconds);
            runner.results.back().tensor_name = tensor_name;
            runner.results.back().tensor_type = info.type_name;
        };
        batch_check("blk.0.ffn_gate_exps.weight", "matvec_q4k_expert_batch", 0);
        const TensorInfo & down = model.tensor("blk.0.ffn_down_exps.weight");
        batch_check("blk.0.ffn_down_exps.weight",
                    down.type_name == "Q4_K" ? "matvec_q4k_expert_batch"
                                             : "matvec_q6k_expert_batch",
                    static_cast<int64_t>(down.shape[0]));

        auto token_check = [&](const std::string & tensor_name,
                               const std::string & kernel_name, int x_by_token,
                               int64_t n_tokens = 4, int tokens_per_group = 1) {
            const TensorInfo & info = model.tensor(tensor_name);
            if (info.shape.size() != 3) {
                return;
            }
            const int64_t cols = static_cast<int64_t>(info.shape[0]);
            const int64_t rows = static_cast<int64_t>(info.shape[1]);
            const int64_t block_bytes = info.type_name == "Q6_K"   ? 210
                                        : info.type_name == "Q4_K" ? 144
                                                                   : 0;
            if (block_bytes == 0 || cols % 256 != 0) {
                return;
            }
            const int64_t expert = 1;
            const uint64_t row_bytes =
                static_cast<uint64_t>(cols / 256) * static_cast<uint64_t>(block_bytes);
            const uint64_t expert_bytes = row_bytes * static_cast<uint64_t>(rows);
            const std::vector<uint8_t> all = model.tensor_bytes(tensor_name);
            std::vector<int32_t> ids(static_cast<size_t>(n_tokens));
            std::iota(ids.begin(), ids.end(), 0);
            std::vector<float> input(static_cast<size_t>(n_tokens * cols));
            for (size_t index = 0; index < input.size(); ++index) {
                input[index] = static_cast<float>(static_cast<int>(index % 13) - 6) / 6.0f;
            }
            std::vector<uint8_t> slice(
                all.begin() + static_cast<std::ptrdiff_t>(expert * expert_bytes),
                all.begin() + static_cast<std::ptrdiff_t>((expert + 1) * expert_bytes));
            const std::vector<float> reference = dequantize_tensor(
                slice, info.type_name,
                {static_cast<uint64_t>(cols), static_cast<uint64_t>(rows)});
            std::vector<float> expected(static_cast<size_t>(n_tokens * rows));
            for (int64_t token = 0; token < n_tokens; ++token) {
                std::vector<float> vector(input.begin() + static_cast<std::ptrdiff_t>(token * cols),
                                          input.begin() + static_cast<std::ptrdiff_t>((token + 1) * cols));
                if (!x_by_token) {
                    vector.assign(input.begin() + static_cast<std::ptrdiff_t>(token * cols),
                                  input.begin() + static_cast<std::ptrdiff_t>((token + 1) * cols));
                }
                std::vector<float> row;
                matvec(reference, rows, cols, vector, row);
                std::copy(row.begin(), row.end(),
                          expected.begin() + static_cast<std::ptrdiff_t>(token * rows));
            }
            void * weights = runtime.create_buffer(all.data(), all.size());
            void * x = runtime.create_buffer(input.data(), input.size() * sizeof(float));
            void * out = runtime.create_empty_buffer(expected.size() * sizeof(float));
            void * id_buffer = runtime.create_buffer(ids.data(), ids.size() * sizeof(int32_t));
            void * kernel = runtime.kernel(kernel_name);
            std::vector<KernelArg> args = {
                KernelArg::buffer_arg(weights), KernelArg::buffer_arg(x),
                KernelArg::buffer_arg(out),
                KernelArg::int_arg(static_cast<int32_t>(cols)),
                KernelArg::int_arg(static_cast<int32_t>(expert * expert_bytes)),
                KernelArg::buffer_arg(id_buffer),
                KernelArg::int_arg(static_cast<int32_t>(cols)),
                KernelArg::int_arg(x_by_token)};
            if (tokens_per_group > 1) {
                args.push_back(KernelArg::int_arg(static_cast<int32_t>(n_tokens)));
            }
            const size_t columns = static_cast<size_t>(
                tokens_per_group > 1 ? (n_tokens + tokens_per_group - 1) / tokens_per_group
                                     : n_tokens);
            double wall = 0.0;
            double device_seconds = 0.0;
            runner.measure(kernel,
                           {static_cast<size_t>(rows * 8), columns},
                           {static_cast<size_t>(8), static_cast<size_t>(1)}, args, wall,
                           device_seconds);
            runner.add(kernel_name, std::to_string(n_tokens) + "x" + std::to_string(rows) +
                                        "x" + std::to_string(cols),
                       compare(read_float_buffer(runtime, out, expected.size()), expected),
                       5e-3, wall, device_seconds);
            runner.results.back().tensor_name = tensor_name;
            runner.results.back().tensor_type = info.type_name;
        };
        token_check("blk.0.ffn_gate_exps.weight", "matvec_q4k_expert_tokens", 1);
        token_check("blk.0.ffn_down_exps.weight",
                    down.type_name == "Q4_K" ? "matvec_q4k_expert_tokens"
                                             : "matvec_q6k_expert_tokens",
                    0);
        token_check("blk.0.ffn_gate_exps.weight", "matvec_q4k_expert_tokens_t4", 1, 4, 4);
        token_check("blk.0.ffn_down_exps.weight",
                    down.type_name == "Q4_K" ? "matvec_q4k_expert_tokens_t4"
                                             : "matvec_q6k_expert_tokens_t4",
                    0, 4, 4);
        token_check("blk.0.ffn_gate_exps.weight", "matvec_q4k_expert_tokens_t4", 1, 3, 4);
        token_check("blk.0.ffn_gate_exps.weight", "matvec_q4k_expert_tokens_t8", 1, 8, 8);
        token_check("blk.0.ffn_down_exps.weight",
                    down.type_name == "Q4_K" ? "matvec_q4k_expert_tokens_t8"
                                             : "matvec_q6k_expert_tokens_t8",
                    0, 8, 8);
        token_check("blk.0.ffn_gate_exps.weight", "matvec_q4k_expert_tokens_t8", 1, 5, 8);
        token_check("blk.0.ffn_down_exps.weight",
                    down.type_name == "Q4_K" ? "matvec_q4k_expert_tokens_t8"
                                             : "matvec_q6k_expert_tokens_t8",
                    0, 5, 8);
        token_check("blk.0.ffn_down_exps.weight",
                    down.type_name == "Q4_K" ? "matvec_q4k_expert_tokens_t4"
                                             : "matvec_q6k_expert_tokens_t4",
                    0, 3, 4);
    }

    {
        // P2.3 synthetic gates: no model in the workspace uses Q5_K, F16 or
        // BF16 weights, so build small exact matrices and compare the kernels
        // against the CPU decoder.
        const int64_t rows = 32;
        const int64_t cols = 256;
        if (device.half_storage) {
            const std::vector<uint8_t> q5k = make_q5k_matrix(rows, cols);
            const std::vector<float> q5k_reference = dequantize_tensor(
                q5k, "Q5_K", {static_cast<uint64_t>(cols), static_cast<uint64_t>(rows)});
            run_synthetic_matvec(runtime, runner, "Q5_K", "matvec_q5k_batch", q5k,
                                 q5k_reference, rows, cols);
            run_synthetic_embedding(runtime, runner, "Q5_K", "embedding_q5k_f32", q5k,
                                    q5k_reference, rows, cols, false);

            std::vector<float> values(static_cast<size_t>(rows * cols));
            for (size_t index = 0; index < values.size(); ++index) {
                values[index] = static_cast<float>(static_cast<int>(index % 17) - 8) + 0.5f;
            }
            const std::vector<uint8_t> f16 = make_float16_matrix(values, false);
            const std::vector<float> f16_reference = dequantize_tensor(
                f16, "F16", {static_cast<uint64_t>(cols), static_cast<uint64_t>(rows)});
            run_synthetic_matvec(runtime, runner, "F16", "matvec_f16_batch", f16,
                                 f16_reference, rows, cols);
            run_synthetic_embedding(runtime, runner, "F16", "embedding_f16_f32", f16,
                                    f16_reference, rows, cols, true);
        } else {
            skipped.push_back("Q5_K/F16 synthetic gates skipped: cl_khr_fp16 is not advertised");
        }
        std::vector<float> values(static_cast<size_t>(rows * cols));
        for (size_t index = 0; index < values.size(); ++index) {
            values[index] = static_cast<float>(static_cast<int>(index % 17) - 8);
        }
        const std::vector<uint8_t> bf16 = make_float16_matrix(values, true);
        const std::vector<float> bf16_reference = dequantize_tensor(
            bf16, "BF16", {static_cast<uint64_t>(cols), static_cast<uint64_t>(rows)});
        run_synthetic_matvec(runtime, runner, "BF16", "matvec_bf16_batch", bf16,
                             bf16_reference, rows, cols);
        run_synthetic_embedding(runtime, runner, "BF16", "embedding_bf16_f32", bf16,
                                bf16_reference, rows, cols, true);
    }

    bool passed = true;
    Json operators = Json::array();
    for (const auto & result : runner.results) {
        passed = passed && result.passed;
        operators.push_back(result.describe());
    }

    Json evidence = Json::object();
    evidence["schema_version"] = "intelhd-engine-evidence/1";
    evidence["kind"] = "opencl_operator_checks";
    evidence["created_at"] = utc_now_iso();
    evidence["status"] = passed ? "pass" : "fail";
    evidence["model_path"] = model_path.empty() ? Json(nullptr) : Json(model_path);
    evidence["model_sha256"] = effective_sha ? Json(*effective_sha) : Json(nullptr);
    evidence["device"] = device.describe();
    evidence["build"] = Json::object();
    evidence["build"]["options"] = build.options;
    evidence["build"]["build_seconds"] = build.build_seconds;
    evidence["build"]["build_log"] = build.build_log;
    evidence["build"]["source_sha256"] = build.source_sha256;
    evidence["build"]["cache_key"] = build.cache_key;
    evidence["build"]["persistent_binary_cache"] = false;
    evidence["operators"] = operators;
    evidence["counters"] = Json::object();
    evidence["counters"]["kernel_calls"] = runtime.kernel_calls();
    evidence["counters"]["kernel_finishes"] = runtime.finish_count();
    evidence["counters"]["bytes_written"] = runtime.bytes_written();
    evidence["counters"]["bytes_read"] = runtime.bytes_read();
    evidence["skipped"] = json_string_array(skipped);
    evidence["limits"] = json_string_array(
        {"numeric checks cover isolated operators, not a model run",
         "kernel timings include enqueue+finish and are diagnostic, not tok/s",
         "the queue has CL_QUEUE_PROFILING_ENABLE; device time is event start..end",
         "F16/BF16/Q5_K are covered by synthetic 32x256 kernels; no full-model PPL is run for them",
         "persistent program-binary caching is not implemented yet; only the build key is recorded"});
    evidence["checks"] = static_cast<int64_t>(runner.results.size());
    return evidence;
}

} // namespace ih
