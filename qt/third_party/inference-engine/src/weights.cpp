#include "weights.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "cpu_pool.hpp"
#include "dequant.hpp"
#include "errors.hpp"
#include "kv_cache.hpp"
#include "util.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define IH_X86_SIMD 1
#define IH_AVX2 __attribute__((target("avx2,fma")))
#else
#define IH_X86_SIMD 0
#define IH_AVX2
#endif

namespace ih {
namespace {

inline uint16_t read_u16(const uint8_t * data) {
    return static_cast<uint16_t>(data[0] | (data[1] << 8));
}

inline int8_t read_i8(const uint8_t * data) { return static_cast<int8_t>(data[0]); }

void q3_k_scales(const uint8_t * raw, int8_t * scales) {
    constexpr uint32_t kMask1 = 0x03030303;
    constexpr uint32_t kMask2 = 0x0f0f0f0f;
    uint32_t aux[4] = {0, 0, 0, 0};
    std::memcpy(aux, raw, 12);
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kMask2) | (((tmp >> 4) & kMask1) << 4);
    aux[3] = ((aux[1] >> 4) & kMask2) | (((tmp >> 6) & kMask1) << 4);
    aux[0] = (aux[0] & kMask2) | (((tmp >> 0) & kMask1) << 4);
    aux[1] = (aux[1] & kMask2) | (((tmp >> 2) & kMask1) << 4);
    std::memcpy(scales, aux, 16);
}

void q4_k_scales(const uint8_t * scales, float * sc, float * mn) {
    for (int index = 0; index < 4; ++index) {
        sc[index] = static_cast<float>(scales[index] & 0x3F);
        mn[index] = static_cast<float>(scales[4 + index] & 0x3F);
        sc[index + 4] = static_cast<float>((scales[8 + index] & 0x0F) |
                                           ((scales[index] >> 2) & 0x30));
        mn[index + 4] = static_cast<float>((scales[8 + index] >> 4) |
                                           ((scales[4 + index] >> 2) & 0x30));
    }
}

bool quantized_type(const std::string & name, CpuMatrixType & type) {
    if (name == "Q3_K") { type = CpuMatrixType::q3_k; return true; }
    if (name == "Q4_K") { type = CpuMatrixType::q4_k; return true; }
    if (name == "Q6_K") { type = CpuMatrixType::q6_k; return true; }
    if (name == "Q8_0") { type = CpuMatrixType::q8_0; return true; }
    if (name == "Q5_0") { type = CpuMatrixType::q5_0; return true; }
    if (name == "Q5_1") { type = CpuMatrixType::q5_1; return true; }
    if (name == "Q4_0") { type = CpuMatrixType::q4_0; return true; }
    if (name == "Q4_1") { type = CpuMatrixType::q4_1; return true; }
    return false;
}

bool q4k_q8k_enabled = []() {
    const char * value = std::getenv("IH_CPU_Q4K_FLOAT");
    return !(value != nullptr && value[0] == '1');
}();

int cpu_threads_impl() {
#ifdef _OPENMP
    static const int threads = []() {
        const char * value = std::getenv("IH_CPU_THREADS");
        int count = value != nullptr ? std::atoi(value) : 0;
        if (count <= 0) count = omp_get_max_threads();
        return std::max(1, count);
    }();
    return threads;
#else
    return 1;
#endif
}

bool cpu_has_avx2_impl() {
#if IH_X86_SIMD
    static const bool available = []() {
        if (std::getenv("IH_CPU_NO_AVX2") != nullptr) return false;
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    }();
    return available;
#else
    return false;
#endif
}

#if IH_X86_SIMD
IH_AVX2 float horizontal_sum(__m256 value) {
    __m128 low = _mm256_castps256_ps128(value);
    __m128 high = _mm256_extractf128_ps(value, 1);
    __m128 sum = _mm_add_ps(low, high);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}

IH_AVX2 float dot_q4_k_avx2(const uint8_t * row, int64_t cols, const float * x) {
    const int64_t blocks = cols / 256;
    const __m256i mask = _mm256_set1_epi32(0x0F);
    __m256 accumulator = _mm256_setzero_ps();
    for (int64_t block = 0; block < blocks; ++block) {
        const uint8_t * blk = row + block * 144;
        const float d = half_to_float(read_u16(blk));
        const float dmin = half_to_float(read_u16(blk + 2));
        float sc[8];
        float mn[8];
        q4_k_scales(blk + 4, sc, mn);
        const uint8_t * qs = blk + 16;
        const float * xb = x + block * 256;
        for (int sub = 0; sub < 8; ++sub) {
            const __m256 scale = _mm256_set1_ps(d * sc[sub]);
            const __m256 minv = _mm256_set1_ps(dmin * mn[sub]);
            const uint8_t * q = qs + (sub >> 1) * 32;
            const float * xs = xb + sub * 32;
            for (int chunk = 0; chunk < 4; ++chunk) {
                const __m128i packed =
                    _mm_loadl_epi64(reinterpret_cast<const __m128i *>(q + chunk * 8));
                __m256i values = _mm256_cvtepu8_epi32(packed);
                if (sub & 1) {
                    values = _mm256_and_si256(_mm256_srli_epi32(values, 4), mask);
                } else {
                    values = _mm256_and_si256(values, mask);
                }
                const __m256 weight = _mm256_sub_ps(
                    _mm256_mul_ps(scale, _mm256_cvtepi32_ps(values)), minv);
                accumulator = _mm256_fmadd_ps(
                    weight, _mm256_loadu_ps(xs + chunk * 8), accumulator);
            }
        }
    }
    return horizontal_sum(accumulator);
}

struct Q8KBlock {
    float d = 0.0f;
    std::array<int8_t, 256> qs{};
    // Q4_K has one offset per 32 values, Q6_K per 16. Convert the sums
    // once per activation block instead of once for every weight row.
    std::array<float, 16> sums{};
};

void quantize_q8_k(const float * x, Q8KBlock * out, int64_t blocks, bool q4) {
    for (int64_t block = 0; block < blocks; ++block) {
        const float * source = x + block * 256;
        float maximum = 0.0f;
        for (int index = 0; index < 256; ++index) {
            maximum = std::max(maximum, std::fabs(source[index]));
        }
        const float d = maximum > 0.0f ? maximum / 127.0f : 1.0f;
        const float inverse = 1.0f / d;
        Q8KBlock & destination = out[block];
        destination.d = d;
        const int group = q4 ? 32 : 16;
        for (int start = 0; start < 256; start += group) {
            int sum = 0;
            for (int index = start; index < start + group; ++index) {
                int value = static_cast<int>(std::lrintf(source[index] * inverse));
                value = std::max(-127, std::min(127, value));
                destination.qs[index] = static_cast<int8_t>(value);
                sum += value;
            }
            destination.sums[start / group] = static_cast<float>(sum);
        }
    }
}

// Keep the portable half conversion, including subnormals, out of the
// inner product. The table is shared across workers and both K formats.
const auto & half_table() {
    static const auto table = [] {
        std::array<float, 1 << 16> values;
        for (size_t i = 0; i < values.size(); ++i)
            values[i] = half_to_float(static_cast<uint16_t>(i));
        return values;
    }();
    return table;
}

// Unpack the same eight 6-bit scales and offsets as q4_k_scales. Bytes 0..7
// contain the first four of each and the high two bits of the remaining
// four. Bytes 8..11 hold the two remaining sets of low nibbles.
IH_AVX2 inline __m128i unpack_q4_k_scales(const uint8_t * src) {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src));
    const __m128i nibbles = _mm_srli_si128(raw, 8);
    const __m128i lo4 = _mm_unpacklo_epi32(nibbles, _mm_srli_epi16(nibbles, 4));
    const __m128i hi2 = _mm_and_si128(_mm_srli_epi16(raw, 2), _mm_set1_epi8(0x30));
    const __m128i second = _mm_or_si128(hi2, _mm_and_si128(lo4, _mm_set1_epi8(0x0F)));
    return _mm_unpacklo_epi32(_mm_and_si128(raw, _mm_set1_epi8(0x3F)), second);
}

// Decode one weight block once for several prompt tokens. Each token keeps
// its own accumulator, in the same subblock and lane order as single-token
// decode. The N=1 specialization also handles the tail of a partial tile.
template<int N>
IH_AVX2 void dot_q4_k_q8_k_avx2(const uint8_t * row, int64_t blocks,
                                const Q8KBlock * x, float * out, int64_t stride) {
    const __m256i mask = _mm256_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    const auto & fp16 = half_table();
    __m256 acc[N]{};
    for (int64_t block = 0; block < blocks; ++block) {
        const uint8_t * blk = row + block * 144;
        const __m128i packed_scales = unpack_q4_k_scales(blk + 4);
        const __m256 scales = _mm256_mul_ps(_mm256_set1_ps(fp16[read_u16(blk)]),
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(packed_scales)));
        const __m256 offsets = _mm256_mul_ps(_mm256_set1_ps(fp16[read_u16(blk + 2)]),
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(packed_scales, 8))));
        alignas(32) float scale[N][8], minv[N][8];
        for (int t = 0; t < N; ++t) {
            const Q8KBlock & xb = x[t * blocks + block];
            const __m256 d = _mm256_set1_ps(xb.d);
            _mm256_store_ps(scale[t], _mm256_mul_ps(scales, d));
            const __m256 sum = _mm256_loadu_ps(xb.sums.data());
            const __m256 correction = _mm256_mul_ps(_mm256_mul_ps(offsets, d), sum);
            // Distribute one offset over eight lanes.
            _mm256_store_ps(minv[t], _mm256_mul_ps(correction, _mm256_set1_ps(0.125f)));
        }
        const uint8_t * qs = blk + 16;
        for (int sub = 0; sub < 8; ++sub) {
            __m256i packed = _mm256_loadu_si256(
                reinterpret_cast<const __m256i *>(qs + (sub >> 1) * 32));
            if (sub & 1) packed = _mm256_srli_epi16(packed, 4);
            packed = _mm256_and_si256(packed, mask);
            for (int t = 0; t < N; ++t) {
                const Q8KBlock & xb = x[t * blocks + block];
                const __m256i q8 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i *>(xb.qs.data() + sub * 32));
                const __m256i values = _mm256_madd_epi16(_mm256_maddubs_epi16(packed, q8), ones);
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(values),
                                         _mm256_set1_ps(scale[t][sub]), acc[t]);
                acc[t] = _mm256_sub_ps(acc[t], _mm256_set1_ps(minv[t][sub]));
            }
        }
    }
    for (int t = 0; t < N; ++t) out[t * stride] = horizontal_sum(acc[t]);
}

template<int N>
IH_AVX2 void dot_q6_k_q8_k_avx2(const uint8_t * row, int64_t blocks,
                                const Q8KBlock * x, float * out, int64_t stride) {
    const __m256i mask_low = _mm256_set1_epi8(0x0F);
    const __m256i mask_high = _mm256_set1_epi8(0x03);
    const __m256i ones = _mm256_set1_epi16(1);
    const auto & fp16 = half_table();
    __m256 acc[N]{};
    for (int64_t block = 0; block < blocks; ++block) {
        const uint8_t * base = row + block * 210;
        const __m256 d = _mm256_set1_ps(fp16[read_u16(base + 208)]);
        alignas(32) float scale[N][16], minv[N][16];
        for (int i = 0; i < 16; i += 8) {
            const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(base + 192 + i));
            const __m256 scales = _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(raw)));
            for (int t = 0; t < N; ++t) {
                const Q8KBlock & xb = x[t * blocks + block];
                const __m256 combined = _mm256_mul_ps(scales, _mm256_set1_ps(xb.d));
                _mm256_store_ps(scale[t] + i, combined);
                // One offset of 32 per group of four lanes.
                const __m256 sum = _mm256_loadu_ps(xb.sums.data() + i);
                const __m256 correction = _mm256_mul_ps(_mm256_set1_ps(32.0f), combined);
                _mm256_store_ps(minv[t] + i, _mm256_mul_ps(_mm256_mul_ps(correction, sum),
                                                           _mm256_set1_ps(0.25f)));
            }
        }
        for (int sub = 0; sub < 8; ++sub) {
            const uint8_t * ql = base + (sub >> 2) * 64 + (sub & 1) * 32;
            const uint8_t * qh = base + 128 + (sub >> 2) * 32;
            __m256i low = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ql));
            if (sub & 2) low = _mm256_srli_epi16(low, 4);
            low = _mm256_and_si256(low, mask_low);
            __m256i high = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qh));
            high = _mm256_and_si256(_mm256_srli_epi16(high, (sub & 3) * 2), mask_high);
            const __m256i q6 = _mm256_or_si256(low, _mm256_slli_epi16(high, 4));
            for (int t = 0; t < N; ++t) {
                const Q8KBlock & xb = x[t * blocks + block];
                const __m256i q8 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i *>(xb.qs.data() + sub * 32));
                const __m256i dot = _mm256_madd_epi16(_mm256_maddubs_epi16(q6, q8), ones);
                const __m256 factor = _mm256_set_m128(
                    _mm_set1_ps(scale[t][2 * sub + 1]), _mm_set1_ps(scale[t][2 * sub]));
                const __m256 offset = _mm256_set_m128(
                    _mm_set1_ps(minv[t][2 * sub + 1]), _mm_set1_ps(minv[t][2 * sub]));
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), factor, acc[t]);
                acc[t] = _mm256_sub_ps(acc[t], offset);
            }
        }
    }
    for (int t = 0; t < N; ++t) out[t * stride] = horizontal_sum(acc[t]);
}

// Two matrices with the same shape consume the same Q8_K activation blocks.
// Keeping one decoded activation copy in registers halves that traffic while
// each row keeps the single-matrix accumulation order and rounding.
template<int N>
IH_AVX2 void dot_q4_k_pair_q8_k_avx2(const uint8_t * row0, const uint8_t * row1,
                                     int64_t blocks, const Q8KBlock * x,
                                     float * out0, float * out1, int64_t stride) {
    const __m256i mask = _mm256_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    const auto & fp16 = half_table();
    __m256 acc0[N]{};
    __m256 acc1[N]{};
    for (int64_t block = 0; block < blocks; ++block) {
        const uint8_t * blk0 = row0 + block * 144;
        const uint8_t * blk1 = row1 + block * 144;
        const __m128i packed_scales0 = unpack_q4_k_scales(blk0 + 4);
        const __m128i packed_scales1 = unpack_q4_k_scales(blk1 + 4);
        const __m256 scales0 = _mm256_mul_ps(
            _mm256_set1_ps(fp16[read_u16(blk0)]),
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(packed_scales0)));
        const __m256 offsets0 = _mm256_mul_ps(
            _mm256_set1_ps(fp16[read_u16(blk0 + 2)]),
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(packed_scales0, 8))));
        const __m256 scales1 = _mm256_mul_ps(
            _mm256_set1_ps(fp16[read_u16(blk1)]),
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(packed_scales1)));
        const __m256 offsets1 = _mm256_mul_ps(
            _mm256_set1_ps(fp16[read_u16(blk1 + 2)]),
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(packed_scales1, 8))));
        alignas(32) float scale0[N][8], minv0[N][8];
        alignas(32) float scale1[N][8], minv1[N][8];
        for (int t = 0; t < N; ++t) {
            const Q8KBlock & xb = x[t * blocks + block];
            const __m256 d = _mm256_set1_ps(xb.d);
            _mm256_store_ps(scale0[t], _mm256_mul_ps(scales0, d));
            _mm256_store_ps(scale1[t], _mm256_mul_ps(scales1, d));
            const __m256 sum = _mm256_loadu_ps(xb.sums.data());
            const __m256 correction0 = _mm256_mul_ps(_mm256_mul_ps(offsets0, d), sum);
            const __m256 correction1 = _mm256_mul_ps(_mm256_mul_ps(offsets1, d), sum);
            _mm256_store_ps(minv0[t], _mm256_mul_ps(correction0, _mm256_set1_ps(0.125f)));
            _mm256_store_ps(minv1[t], _mm256_mul_ps(correction1, _mm256_set1_ps(0.125f)));
        }
        const uint8_t * qs0 = blk0 + 16;
        const uint8_t * qs1 = blk1 + 16;
        for (int sub = 0; sub < 8; ++sub) {
            __m256i packed0 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i *>(qs0 + (sub >> 1) * 32));
            __m256i packed1 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i *>(qs1 + (sub >> 1) * 32));
            if (sub & 1) {
                packed0 = _mm256_srli_epi16(packed0, 4);
                packed1 = _mm256_srli_epi16(packed1, 4);
            }
            packed0 = _mm256_and_si256(packed0, mask);
            packed1 = _mm256_and_si256(packed1, mask);
            for (int t = 0; t < N; ++t) {
                const Q8KBlock & xb = x[t * blocks + block];
                const __m256i q8 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i *>(xb.qs.data() + sub * 32));
                const __m256i values0 =
                    _mm256_madd_epi16(_mm256_maddubs_epi16(packed0, q8), ones);
                acc0[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(values0),
                                          _mm256_set1_ps(scale0[t][sub]), acc0[t]);
                acc0[t] = _mm256_sub_ps(acc0[t], _mm256_set1_ps(minv0[t][sub]));
                const __m256i values1 =
                    _mm256_madd_epi16(_mm256_maddubs_epi16(packed1, q8), ones);
                acc1[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(values1),
                                          _mm256_set1_ps(scale1[t][sub]), acc1[t]);
                acc1[t] = _mm256_sub_ps(acc1[t], _mm256_set1_ps(minv1[t][sub]));
            }
        }
    }
    for (int t = 0; t < N; ++t) {
        out0[t * stride] = horizontal_sum(acc0[t]);
        out1[t * stride] = horizontal_sum(acc1[t]);
    }
}

template<int N>
IH_AVX2 void dot_q6_k_pair_q8_k_avx2(const uint8_t * row0, const uint8_t * row1,
                                     int64_t blocks, const Q8KBlock * x,
                                     float * out0, float * out1, int64_t stride) {
    const __m256i mask_low = _mm256_set1_epi8(0x0F);
    const __m256i mask_high = _mm256_set1_epi8(0x03);
    const __m256i ones = _mm256_set1_epi16(1);
    const auto & fp16 = half_table();
    __m256 acc0[N]{};
    __m256 acc1[N]{};
    for (int64_t block = 0; block < blocks; ++block) {
        const uint8_t * base0 = row0 + block * 210;
        const uint8_t * base1 = row1 + block * 210;
        const __m256 d0 = _mm256_set1_ps(fp16[read_u16(base0 + 208)]);
        const __m256 d1 = _mm256_set1_ps(fp16[read_u16(base1 + 208)]);
        alignas(32) float scale0[N][16], minv0[N][16];
        alignas(32) float scale1[N][16], minv1[N][16];
        for (int i = 0; i < 16; i += 8) {
            const __m128i raw0 =
                _mm_loadl_epi64(reinterpret_cast<const __m128i *>(base0 + 192 + i));
            const __m128i raw1 =
                _mm_loadl_epi64(reinterpret_cast<const __m128i *>(base1 + 192 + i));
            const __m256 scales0 =
                _mm256_mul_ps(d0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(raw0)));
            const __m256 scales1 =
                _mm256_mul_ps(d1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(raw1)));
            for (int t = 0; t < N; ++t) {
                const Q8KBlock & xb = x[t * blocks + block];
                const __m256 combined0 = _mm256_mul_ps(scales0, _mm256_set1_ps(xb.d));
                const __m256 combined1 = _mm256_mul_ps(scales1, _mm256_set1_ps(xb.d));
                _mm256_store_ps(scale0[t] + i, combined0);
                _mm256_store_ps(scale1[t] + i, combined1);
                const __m256 sum = _mm256_loadu_ps(xb.sums.data() + i);
                const __m256 correction0 =
                    _mm256_mul_ps(_mm256_set1_ps(32.0f), combined0);
                const __m256 correction1 =
                    _mm256_mul_ps(_mm256_set1_ps(32.0f), combined1);
                _mm256_store_ps(minv0[t] + i,
                                _mm256_mul_ps(_mm256_mul_ps(correction0, sum),
                                              _mm256_set1_ps(0.25f)));
                _mm256_store_ps(minv1[t] + i,
                                _mm256_mul_ps(_mm256_mul_ps(correction1, sum),
                                              _mm256_set1_ps(0.25f)));
            }
        }
        for (int sub = 0; sub < 8; ++sub) {
            const uint8_t * ql0 = base0 + (sub >> 2) * 64 + (sub & 1) * 32;
            const uint8_t * qh0 = base0 + 128 + (sub >> 2) * 32;
            __m256i low0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ql0));
            if (sub & 2) low0 = _mm256_srli_epi16(low0, 4);
            low0 = _mm256_and_si256(low0, mask_low);
            __m256i high0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qh0));
            high0 = _mm256_and_si256(_mm256_srli_epi16(high0, (sub & 3) * 2), mask_high);
            const __m256i q60 = _mm256_or_si256(low0, _mm256_slli_epi16(high0, 4));

            const uint8_t * ql1 = base1 + (sub >> 2) * 64 + (sub & 1) * 32;
            const uint8_t * qh1 = base1 + 128 + (sub >> 2) * 32;
            __m256i low1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ql1));
            if (sub & 2) low1 = _mm256_srli_epi16(low1, 4);
            low1 = _mm256_and_si256(low1, mask_low);
            __m256i high1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qh1));
            high1 = _mm256_and_si256(_mm256_srli_epi16(high1, (sub & 3) * 2), mask_high);
            const __m256i q61 = _mm256_or_si256(low1, _mm256_slli_epi16(high1, 4));

            for (int t = 0; t < N; ++t) {
                const Q8KBlock & xb = x[t * blocks + block];
                const __m256i q8 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i *>(xb.qs.data() + sub * 32));
                const __m256i dot0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q60, q8), ones);
                const __m256 factor0 = _mm256_set_m128(
                    _mm_set1_ps(scale0[t][2 * sub + 1]), _mm_set1_ps(scale0[t][2 * sub]));
                const __m256 offset0 = _mm256_set_m128(
                    _mm_set1_ps(minv0[t][2 * sub + 1]), _mm_set1_ps(minv0[t][2 * sub]));
                acc0[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot0), factor0, acc0[t]);
                acc0[t] = _mm256_sub_ps(acc0[t], offset0);

                const __m256i dot1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q61, q8), ones);
                const __m256 factor1 = _mm256_set_m128(
                    _mm_set1_ps(scale1[t][2 * sub + 1]), _mm_set1_ps(scale1[t][2 * sub]));
                const __m256 offset1 = _mm256_set_m128(
                    _mm_set1_ps(minv1[t][2 * sub + 1]), _mm_set1_ps(minv1[t][2 * sub]));
                acc1[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot1), factor1, acc1[t]);
                acc1[t] = _mm256_sub_ps(acc1[t], offset1);
            }
        }
    }
    for (int t = 0; t < N; ++t) {
        out0[t * stride] = horizontal_sum(acc0[t]);
        out1[t * stride] = horizontal_sum(acc1[t]);
    }
}

IH_AVX2 float dot_q6_k_avx2(const uint8_t * row, int64_t cols, const float * x) {
    const int64_t blocks = cols / 256;
    const __m256i mask = _mm256_set1_epi32(0x0F);
    const __m256i high_mask = _mm256_set1_epi32(0x03);
    __m256 accumulator = _mm256_setzero_ps();
    for (int64_t block = 0; block < blocks; ++block) {
        const uint8_t * base = row + block * 210;
        const uint8_t * ql = base;
        const uint8_t * qh = base + 128;
        const int8_t * scales = reinterpret_cast<const int8_t *>(base + 192);
        const float d = half_to_float(read_u16(base + 208));
        const float * xb = x + block * 256;
        for (int sub = 0; sub < 8; ++sub) {
            const uint8_t * ql_sub = ql + (sub >> 2) * 64 + (sub & 1) * 32;
            const uint8_t * qh_sub = qh + (sub >> 2) * 32;
            const int shift = (sub & 3) * 2;
            for (int chunk = 0; chunk < 4; ++chunk) {
                const __m128i ql_bytes =
                    _mm_loadl_epi64(reinterpret_cast<const __m128i *>(ql_sub + chunk * 8));
                const __m128i qh_bytes =
                    _mm_loadl_epi64(reinterpret_cast<const __m128i *>(qh_sub + chunk * 8));
                __m256i low = _mm256_cvtepu8_epi32(ql_bytes);
                if (sub & 2) {
                    low = _mm256_srli_epi32(low, 4);
                }
                low = _mm256_and_si256(low, mask);
                __m256i high = _mm256_cvtepu8_epi32(qh_bytes);
                high = _mm256_and_si256(_mm256_srli_epi32(high, shift), high_mask);
                const __m256i values = _mm256_sub_epi32(
                    _mm256_or_si256(low, _mm256_slli_epi32(high, 4)),
                    _mm256_set1_epi32(32));
                const float scale =
                    d * static_cast<float>(scales[sub * 2 + (chunk >= 2 ? 1 : 0)]);
                accumulator = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(values)),
                    _mm256_loadu_ps(xb + sub * 32 + chunk * 8), accumulator);
            }
        }
    }
    return horizontal_sum(accumulator);
}

IH_AVX2 float dot_q8_0_avx2(const uint8_t * row, int64_t cols, const float * x) {
    const int64_t blocks = cols / 32;
    __m256 accumulator = _mm256_setzero_ps();
    for (int64_t block = 0; block < blocks; ++block) {
        const uint8_t * blk = row + block * 34;
        const __m256 scale = _mm256_set1_ps(half_to_float(read_u16(blk)));
        const uint8_t * q = blk + 2;
        const float * xb = x + block * 32;
        for (int chunk = 0; chunk < 4; ++chunk) {
            const __m128i packed =
                _mm_loadl_epi64(reinterpret_cast<const __m128i *>(q + chunk * 8));
            const __m256 values = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(packed));
            accumulator = _mm256_fmadd_ps(
                _mm256_mul_ps(scale, values), _mm256_loadu_ps(xb + chunk * 8),
                accumulator);
        }
    }
    return horizontal_sum(accumulator);
}
#endif // IH_X86_SIMD

float quantized_dot(const uint8_t * row, CpuMatrixType type, int64_t cols, const float * x) {
#if IH_X86_SIMD
    if (cpu_has_avx2_impl()) {
        if (type == CpuMatrixType::q4_k) {
            return dot_q4_k_avx2(row, cols, x);
        }
        if (type == CpuMatrixType::q6_k) {
            return dot_q6_k_avx2(row, cols, x);
        }
        if (type == CpuMatrixType::q8_0) {
            return dot_q8_0_avx2(row, cols, x);
        }
    }
#endif
    float sum = 0.0f;
    if (type == CpuMatrixType::q3_k) {
        const int64_t blocks = cols / 256;
        for (int64_t block = 0; block < blocks; ++block) {
            const uint8_t * hm = row + block * 110;
            const uint8_t * q = hm + 32;
            int8_t scales[16];
            q3_k_scales(hm + 96, scales);
            const float d = half_to_float(read_u16(hm + 108));
            const float * xb = x + block * 256;
            int position = 0;
            uint8_t m = 1;
            int is = 0;
            for (int half = 0; half < 2; ++half) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    const float dl0 = d * static_cast<float>(scales[is++] - 32);
                    for (int l = 0; l < 16; ++l) {
                        const int value = static_cast<int>((q[l] >> shift) & 0x03) -
                                          ((hm[l] & m) ? 0 : 4);
                        sum += dl0 * static_cast<float>(value) * xb[position++];
                    }
                    const float dl1 = d * static_cast<float>(scales[is++] - 32);
                    for (int l = 0; l < 16; ++l) {
                        const int value = static_cast<int>((q[l + 16] >> shift) & 0x03) -
                                          ((hm[l + 16] & m) ? 0 : 4);
                        sum += dl1 * static_cast<float>(value) * xb[position++];
                    }
                    shift += 2;
                    m <<= 1;
                }
                q += 32;
            }
        }
    } else if (type == CpuMatrixType::q4_k) {
        const int64_t blocks = cols / 256;
        for (int64_t block = 0; block < blocks; ++block) {
            const uint8_t * blk = row + block * 144;
            const float d = half_to_float(read_u16(blk));
            const float dmin = half_to_float(read_u16(blk + 2));
            float sc[8];
            float mn[8];
            q4_k_scales(blk + 4, sc, mn);
            const uint8_t * qs = blk + 16;
            const float * xb = x + block * 256;
            for (int sub = 0; sub < 8; ++sub) {
                const float scale = d * sc[sub];
                const float minv = dmin * mn[sub];
                const uint8_t * q = qs + (sub >> 1) * 32;
                for (int index = 0; index < 32; ++index) {
                    const int value = (sub & 1) ? (q[index] >> 4) : (q[index] & 0x0F);
                    sum += (scale * static_cast<float>(value) - minv) *
                           xb[sub * 32 + index];
                }
            }
        }
    } else if (type == CpuMatrixType::q6_k) {
        const int64_t blocks = cols / 256;
        for (int64_t block = 0; block < blocks; ++block) {
            const uint8_t * blk = row + block * 210;
            const uint8_t * ql = blk;
            const uint8_t * qh = blk + 128;
            const int8_t * scales = reinterpret_cast<const int8_t *>(blk + 192);
            const float d = half_to_float(read_u16(blk + 208));
            const float * xb = x + block * 256;
            for (int sub = 0; sub < 8; ++sub) {
                const float scale = d * static_cast<float>(scales[sub * 2]);
                const float scale2 = d * static_cast<float>(scales[sub * 2 + 1]);
                for (int index = 0; index < 32; ++index) {
                    const int ql_index = (sub >> 2) * 64 + (sub & 1) * 32 + index;
                    const int low = (sub & 2) ? ((ql[ql_index] >> 4) & 0x0F)
                                              : (ql[ql_index] & 0x0F);
                    const int qh_index = (sub >> 2) * 32 + index;
                    const int high = (qh[qh_index] >> ((sub & 3) * 2)) & 0x03;
                    const int value = (low | (high << 4)) - 32;
                    const float group_scale = (index < 16) ? scale : scale2;
                    sum += group_scale * static_cast<float>(value) * xb[sub * 32 + index];
                }
            }
        }
    } else if (type == CpuMatrixType::q8_0) {
        const int64_t blocks = cols / 32;
        for (int64_t block = 0; block < blocks; ++block) {
            const uint8_t * blk = row + block * 34;
            const float d = half_to_float(read_u16(blk));
            const float * xb = x + block * 32;
            for (int index = 0; index < 32; ++index) {
                sum += d * static_cast<float>(read_i8(blk + 2 + index)) * xb[index];
            }
        }
    } else if (type == CpuMatrixType::q5_0) {
        const int64_t blocks = cols / 32;
        for (int64_t block = 0; block < blocks; ++block) {
            const uint8_t * blk = row + block * 22;
            const float d = half_to_float(read_u16(blk));
            const uint32_t high = static_cast<uint32_t>(blk[2]) |
                                  (static_cast<uint32_t>(blk[3]) << 8) |
                                  (static_cast<uint32_t>(blk[4]) << 16) |
                                  (static_cast<uint32_t>(blk[5]) << 24);
            const float * xb = x + block * 32;
            for (int index = 0; index < 16; ++index) {
                const int low = (blk[6 + index] & 0x0F) | (((high >> index) & 1u) << 4);
                const int high_nibble =
                    (blk[6 + index] >> 4) | (((high >> (index + 16)) & 1u) << 4);
                sum += d * static_cast<float>(low - 16) * xb[index];
                sum += d * static_cast<float>(high_nibble - 16) * xb[16 + index];
            }
        }
    } else if (type == CpuMatrixType::q5_1) {
        const int64_t blocks = cols / 32;
        for (int64_t block = 0; block < blocks; ++block) {
            const uint8_t * blk = row + block * 24;
            const float d = half_to_float(read_u16(blk));
            const float m = half_to_float(read_u16(blk + 2));
            const uint32_t high = static_cast<uint32_t>(blk[4]) |
                                  (static_cast<uint32_t>(blk[5]) << 8) |
                                  (static_cast<uint32_t>(blk[6]) << 16) |
                                  (static_cast<uint32_t>(blk[7]) << 24);
            const float * xb = x + block * 32;
            for (int index = 0; index < 16; ++index) {
                const int low = (blk[8 + index] & 0x0F) | (((high >> index) & 1u) << 4);
                const int high_nibble =
                    (blk[8 + index] >> 4) | (((high >> (index + 16)) & 1u) << 4);
                sum += (d * static_cast<float>(low) + m) * xb[index];
                sum += (d * static_cast<float>(high_nibble) + m) * xb[16 + index];
            }
        }
    } else if (type == CpuMatrixType::q4_0) {
        const int64_t blocks = cols / 32;
        for (int64_t block = 0; block < blocks; ++block) {
            const uint8_t * blk = row + block * 18;
            const float d = half_to_float(read_u16(blk));
            const float * xb = x + block * 32;
            for (int index = 0; index < 16; ++index) {
                sum += d * static_cast<float>((blk[2 + index] & 0x0F) - 8) * xb[index];
                sum += d * static_cast<float>((blk[2 + index] >> 4) - 8) * xb[16 + index];
            }
        }
    } else if (type == CpuMatrixType::q4_1) {
        const int64_t blocks = cols / 32;
        for (int64_t block = 0; block < blocks; ++block) {
            const uint8_t * blk = row + block * 20;
            const float d = half_to_float(read_u16(blk));
            const float m = half_to_float(read_u16(blk + 2));
            const float * xb = x + block * 32;
            for (int index = 0; index < 16; ++index) {
                sum += (d * static_cast<float>(blk[4 + index] & 0x0F) + m) * xb[index];
                sum += (d * static_cast<float>(blk[4 + index] >> 4) + m) * xb[16 + index];
            }
        }
    }
    return sum;
}

void quantized_row(const uint8_t * row, CpuMatrixType type, int64_t cols, float * out) {
    int64_t position = 0;
    if (type == CpuMatrixType::q3_k) {
        const int64_t blocks = cols / 256;
        for (int64_t block = 0; block < blocks; ++block) {
            const uint8_t * hm = row + block * 110;
            const uint8_t * q = hm + 32;
            int8_t scales[16];
            q3_k_scales(hm + 96, scales);
            const float d = half_to_float(read_u16(hm + 108));
            uint8_t m = 1;
            int is = 0;
            for (int half = 0; half < 2; ++half) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    const float dl0 = d * static_cast<float>(scales[is++] - 32);
                    for (int l = 0; l < 16; ++l) {
                        const int value = static_cast<int>((q[l] >> shift) & 0x03) -
                                          ((hm[l] & m) ? 0 : 4);
                        out[position++] = dl0 * static_cast<float>(value);
                    }
                    const float dl1 = d * static_cast<float>(scales[is++] - 32);
                    for (int l = 0; l < 16; ++l) {
                        const int value = static_cast<int>((q[l + 16] >> shift) & 0x03) -
                                          ((hm[l + 16] & m) ? 0 : 4);
                        out[position++] = dl1 * static_cast<float>(value);
                    }
                    shift += 2;
                    m <<= 1;
                }
                q += 32;
            }
        }
    } else if (type == CpuMatrixType::q4_k) {
        const int64_t blocks = cols / 256;
        for (int64_t block = 0; block < blocks; ++block) {
            const uint8_t * blk = row + block * 144;
            const float d = half_to_float(read_u16(blk));
            const float dmin = half_to_float(read_u16(blk + 2));
            float sc[8];
            float mn[8];
            q4_k_scales(blk + 4, sc, mn);
            const uint8_t * qs = blk + 16;
            for (int sub = 0; sub < 8; ++sub) {
                const float scale = d * sc[sub];
                const float minv = dmin * mn[sub];
                const uint8_t * q = qs + (sub >> 1) * 32;
                for (int index = 0; index < 32; ++index) {
                    const int value = (sub & 1) ? (q[index] >> 4) : (q[index] & 0x0F);
                    out[position++] = scale * static_cast<float>(value) - minv;
                }
            }
        }
    } else if (type == CpuMatrixType::q6_k) {
        const int64_t blocks = cols / 256;
        for (int64_t block = 0; block < blocks; ++block) {
            const uint8_t * blk = row + block * 210;
            const uint8_t * ql = blk;
            const uint8_t * qh = blk + 128;
            const int8_t * scales = reinterpret_cast<const int8_t *>(blk + 192);
            const float d = half_to_float(read_u16(blk + 208));
            for (int sub = 0; sub < 8; ++sub) {
                for (int index = 0; index < 32; ++index) {
                    const int ql_index = (sub >> 2) * 64 + (sub & 1) * 32 + index;
                    const int low = (sub & 2) ? ((ql[ql_index] >> 4) & 0x0F)
                                              : (ql[ql_index] & 0x0F);
                    const int qh_index = (sub >> 2) * 32 + index;
                    const int high = (qh[qh_index] >> ((sub & 3) * 2)) & 0x03;
                    const int value = (low | (high << 4)) - 32;
                    const int group = (sub * 32 + index) >> 4;
                    out[position++] = d * static_cast<float>(scales[group]) *
                                     static_cast<float>(value);
                }
            }
        }
    } else if (type == CpuMatrixType::q8_0) {
        const int64_t blocks = cols / 32;
        for (int64_t block = 0; block < blocks; ++block) {
            const uint8_t * blk = row + block * 34;
            const float d = half_to_float(read_u16(blk));
            for (int index = 0; index < 32; ++index) {
                out[position++] = d * static_cast<float>(read_i8(blk + 2 + index));
            }
        }
    } else if (type == CpuMatrixType::q5_0) {
        const int64_t blocks = cols / 32;
        for (int64_t block = 0; block < blocks; ++block) {
            const uint8_t * blk = row + block * 22;
            const float d = half_to_float(read_u16(blk));
            const uint32_t high = static_cast<uint32_t>(blk[2]) |
                                  (static_cast<uint32_t>(blk[3]) << 8) |
                                  (static_cast<uint32_t>(blk[4]) << 16) |
                                  (static_cast<uint32_t>(blk[5]) << 24);
            for (int index = 0; index < 16; ++index) {
                const int low = (blk[6 + index] & 0x0F) | (((high >> index) & 1u) << 4);
                out[position++] = d * static_cast<float>(low - 16);
            }
            for (int index = 0; index < 16; ++index) {
                const int value =
                    (blk[6 + index] >> 4) | (((high >> (index + 16)) & 1u) << 4);
                out[position++] = d * static_cast<float>(value - 16);
            }
        }
    } else if (type == CpuMatrixType::q5_1) {
        const int64_t blocks = cols / 32;
        for (int64_t block = 0; block < blocks; ++block) {
            const uint8_t * blk = row + block * 24;
            const float d = half_to_float(read_u16(blk));
            const float m = half_to_float(read_u16(blk + 2));
            const uint32_t high = static_cast<uint32_t>(blk[4]) |
                                  (static_cast<uint32_t>(blk[5]) << 8) |
                                  (static_cast<uint32_t>(blk[6]) << 16) |
                                  (static_cast<uint32_t>(blk[7]) << 24);
            for (int index = 0; index < 16; ++index) {
                const int low = (blk[8 + index] & 0x0F) | (((high >> index) & 1u) << 4);
                out[position++] = d * static_cast<float>(low) + m;
            }
            for (int index = 0; index < 16; ++index) {
                const int value =
                    (blk[8 + index] >> 4) | (((high >> (index + 16)) & 1u) << 4);
                out[position++] = d * static_cast<float>(value) + m;
            }
        }
    } else if (type == CpuMatrixType::q4_0) {
        const int64_t blocks = cols / 32;
        for (int64_t block = 0; block < blocks; ++block) {
            const uint8_t * blk = row + block * 18;
            const float d = half_to_float(read_u16(blk));
            for (int index = 0; index < 16; ++index) {
                out[position++] = d * static_cast<float>((blk[2 + index] & 0x0F) - 8);
            }
            for (int index = 0; index < 16; ++index) {
                out[position++] = d * static_cast<float>((blk[2 + index] >> 4) - 8);
            }
        }
    } else if (type == CpuMatrixType::q4_1) {
        const int64_t blocks = cols / 32;
        for (int64_t block = 0; block < blocks; ++block) {
            const uint8_t * blk = row + block * 20;
            const float d = half_to_float(read_u16(blk));
            const float m = half_to_float(read_u16(blk + 2));
            for (int index = 0; index < 16; ++index) {
                out[position++] = d * static_cast<float>(blk[4 + index] & 0x0F) + m;
            }
            for (int index = 0; index < 16; ++index) {
                out[position++] = d * static_cast<float>(blk[4 + index] >> 4) + m;
            }
        }
    }
}

} // namespace

int cpu_threads() { return cpu_threads_impl(); }

int cpu_threads_default() {
#ifdef _OPENMP
    return std::max(1, omp_get_max_threads());
#else
    return 1;
#endif
}

bool cpu_has_avx2() { return cpu_has_avx2_impl(); }

void set_cpu_q4k_q8k(bool enabled) { q4k_q8k_enabled = enabled; }
bool cpu_q4k_q8k_enabled() { return q4k_q8k_enabled; }

uint64_t CpuMatrix::nbytes() const {
    return f32.size() * sizeof(float) + quantized_size();
}

void CpuMatrix::matmul(const float * input, int64_t tokens, float * out) const {
    if (empty()) {
        return;
    }
    const int64_t thread_count = cpu_threads_impl();
#if IH_X86_SIMD
    // Q4_K/Q6_K dominate 7B/8B Q4_K_M. Quantize each activation row once to
    // Q8_K and use the integer dot for both decode and prefill; the old path
    // expanded every weight to f32.
    if (quantized() && (type == CpuMatrixType::q4_k || type == CpuMatrixType::q6_k) &&
        cpu_has_avx2_impl() && cpu_q4k_q8k_enabled() && cols % 256 == 0) {
        const int64_t blocks = cols / 256;
        std::vector<Q8KBlock> quantized_input(
            static_cast<size_t>(blocks * tokens));
        for (int64_t token = 0; token < tokens; ++token) {
            quantize_q8_k(input + token * cols,
                          quantized_input.data() + token * blocks, blocks, type == CpuMatrixType::q4_k);
        }
        const char * row_pair_env = std::getenv("IH_CPU_ROW_PAIR");
        const bool row_pair = rows >= 2 && type == CpuMatrixType::q4_k &&
                              !(row_pair_env != nullptr && row_pair_env[0] == '0');
        const int64_t chunks = row_pair ? (rows + 1) / 2 : rows;
#ifdef _OPENMP
#pragma omp parallel for num_threads(thread_count) schedule(static)
#endif
        for (int64_t chunk = 0; chunk < chunks; ++chunk) {
            const int64_t row = row_pair ? chunk * 2 : chunk;
            const uint8_t * data = quantized_data();
            const uint8_t * row0 = data + static_cast<uint64_t>(row) * row_bytes;
            const bool has_pair = row_pair && row + 1 < rows;
            const uint8_t * row1 = has_pair ? row0 + row_bytes : row0;
            int64_t token = 0;
            for (; token + 4 <= tokens; token += 4) {
                const Q8KBlock * q8 = quantized_input.data() + token * blocks;
                float * dst = out + token * rows + row;
                if (has_pair) {
                    if (type == CpuMatrixType::q4_k)
                        dot_q4_k_pair_q8_k_avx2<4>(row0, row1, blocks, q8, dst, dst + 1, rows);
                    else
                        dot_q6_k_pair_q8_k_avx2<4>(row0, row1, blocks, q8, dst, dst + 1, rows);
                } else if (type == CpuMatrixType::q4_k) {
                    dot_q4_k_q8_k_avx2<4>(row0, blocks, q8, dst, rows);
                } else {
                    dot_q6_k_q8_k_avx2<4>(row0, blocks, q8, dst, rows);
                }
            }
            for (; token < tokens; ++token) {
                const Q8KBlock * q8 = quantized_input.data() + token * blocks;
                float * dst = out + token * rows + row;
                if (has_pair) {
                    if (type == CpuMatrixType::q4_k)
                        dot_q4_k_pair_q8_k_avx2<1>(row0, row1, blocks, q8, dst, dst + 1, rows);
                    else
                        dot_q6_k_pair_q8_k_avx2<1>(row0, row1, blocks, q8, dst, dst + 1, rows);
                } else if (type == CpuMatrixType::q4_k) {
                    dot_q4_k_q8_k_avx2<1>(row0, blocks, q8, dst, rows);
                } else {
                    dot_q6_k_q8_k_avx2<1>(row0, blocks, q8, dst, rows);
                }
            }
        }
        return;
    }
#endif
    // Prefill: dequantize each row once and reuse it for every prompt token.
    // For a single token the block-wise dot is cheaper than materializing f32.
    if (quantized() && tokens > 1) {
#ifdef _OPENMP
#pragma omp parallel num_threads(thread_count)
#endif
        {
            std::vector<float> row_values(static_cast<size_t>(cols));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int64_t row = 0; row < rows; ++row) {
                row_to_float(row, row_values.data());
                for (int64_t token = 0; token < tokens; ++token) {
                    const float * x = input + token * cols;
                    float sum = 0.0f;
#ifdef _OPENMP
#pragma omp simd reduction(+ : sum)
#endif
                    for (int64_t col = 0; col < cols; ++col) {
                        sum += row_values[static_cast<size_t>(col)] * x[col];
                    }
                    out[token * rows + row] = sum;
                }
            }
        }
        return;
    }
#ifdef _OPENMP
#pragma omp parallel for num_threads(thread_count) schedule(static)
#endif
    for (int64_t row = 0; row < rows; ++row) {
        if (quantized()) {
            const uint8_t * row_data =
                quantized_data() + static_cast<uint64_t>(row) * row_bytes;
            for (int64_t token = 0; token < tokens; ++token) {
                out[token * rows + row] =
                    quantized_dot(row_data, type, cols, input + token * cols);
            }
        } else {
            const float * row_data = f32.data() + row * cols;
            for (int64_t token = 0; token < tokens; ++token) {
                const float * x = input + token * cols;
                float sum = 0.0f;
#ifdef _OPENMP
#pragma omp simd reduction(+ : sum)
#endif
                for (int64_t col = 0; col < cols; ++col) {
                    sum += row_data[col] * x[col];
                }
                out[token * rows + row] = sum;
            }
        }
    }
}

bool CpuMatrix::matmul_pair(const CpuMatrix & other, const float * input, int64_t tokens,
                            float * out, float * other_out) const {
    if (empty() || other.empty()) return false;
    if (rows != other.rows || cols != other.cols || type != other.type ||
        row_bytes != other.row_bytes || !quantized() || !other.quantized()) {
        return false;
    }
    if (tokens <= 0) return true;
#if IH_X86_SIMD
    static const bool pair_enabled = []() {
        const char * value = std::getenv("IH_CPU_PAIR_MATMUL");
        return !(value != nullptr && value[0] == '0');
    }();
    if (!pair_enabled || (type != CpuMatrixType::q4_k && type != CpuMatrixType::q6_k) ||
        !cpu_has_avx2_impl() || !cpu_q4k_q8k_enabled() || cols % 256 != 0) {
        return false;
    }
    const int64_t blocks = cols / 256;
    std::vector<Q8KBlock> quantized_input(static_cast<size_t>(blocks * tokens));
    for (int64_t token = 0; token < tokens; ++token) {
        quantize_q8_k(input + token * cols,
                      quantized_input.data() + token * blocks, blocks,
                      type == CpuMatrixType::q4_k);
    }
    const int64_t thread_count = cpu_threads_impl();
    const uint8_t * data0 = quantized_data();
    const uint8_t * data1 = other.quantized_data();
    const bool q4 = type == CpuMatrixType::q4_k;
#ifdef _OPENMP
#pragma omp parallel for num_threads(thread_count) schedule(static)
#endif
    for (int64_t row = 0; row < rows; ++row) {
        const uint8_t * row_data0 = data0 + static_cast<uint64_t>(row) * row_bytes;
        const uint8_t * row_data1 = data1 + static_cast<uint64_t>(row) * row_bytes;
        int64_t token = 0;
        for (; token + 4 <= tokens; token += 4) {
            const Q8KBlock * q8 = quantized_input.data() + token * blocks;
            float * dst0 = out + token * rows + row;
            float * dst1 = other_out + token * rows + row;
            if (q4)
                dot_q4_k_pair_q8_k_avx2<4>(row_data0, row_data1, blocks, q8,
                                           dst0, dst1, rows);
            else
                dot_q6_k_pair_q8_k_avx2<4>(row_data0, row_data1, blocks, q8,
                                           dst0, dst1, rows);
        }
        for (; token < tokens; ++token) {
            const Q8KBlock * q8 = quantized_input.data() + token * blocks;
            float * dst0 = out + token * rows + row;
            float * dst1 = other_out + token * rows + row;
            if (q4)
                dot_q4_k_pair_q8_k_avx2<1>(row_data0, row_data1, blocks, q8,
                                           dst0, dst1, rows);
            else
                dot_q6_k_pair_q8_k_avx2<1>(row_data0, row_data1, blocks, q8,
                                           dst0, dst1, rows);
        }
    }
    return true;
#else
    (void)input;
    (void)out;
    (void)other_out;
    return false;
#endif
}

void CpuMatrix::matmul_with_pool(const float * input, int64_t tokens, float * out,
                                 CpuWorkerPool & pool) const {
    if (empty()) return;
    if (tokens != 1) {
        matmul(input, tokens, out);
        return;
    }
    if (quantized()) {
        pool.parallel_for(0, rows, [&](int64_t begin, int64_t end) {
            for (int64_t row = begin; row < end; ++row) {
                const uint8_t * row_data =
                    quantized_data() + static_cast<uint64_t>(row) * row_bytes;
                out[row] = quantized_dot(row_data, type, cols, input);
            }
        });
    } else {
        pool.parallel_for(0, rows, [&](int64_t begin, int64_t end) {
            for (int64_t row = begin; row < end; ++row) {
                const float * row_data = f32.data() + row * cols;
                float sum = 0.0f;
#ifdef _OPENMP
#pragma omp simd reduction(+ : sum)
#endif
                for (int64_t col = 0; col < cols; ++col) {
                    sum += row_data[col] * input[col];
                }
                out[row] = sum;
            }
        });
    }
}

void CpuMatrix::row_to_float(int64_t row, float * out) const {
    if (quantized()) {
        quantized_row(quantized_data() + static_cast<uint64_t>(row) * row_bytes, type, cols, out);
    } else {
        std::copy(f32.data() + row * cols, f32.data() + (row + 1) * cols, out);
    }
}

uint64_t LayerWeights::nbytes() const {
    uint64_t total =
        (attn_norm.size() + bq.size() + bk.size() + bv.size() + q_norm.size() +
         k_norm.size() + ffn_norm.size() + post_attention_norm.size() +
         shortconv_taps.size() + post_ffw_norm.size() + mamba_norm.size() +
         mamba_norm2.size() + mamba_dt_bias.size() + mamba_B_bias.size() +
         mamba_C_bias.size() + mamba_B_norm.size() + mamba_C_norm.size() +
         mamba_mimo_x.size() + mamba_mimo_z.size() + mamba_mimo_o.size() +
         mamba_D.size()) *
            sizeof(float) +
        wq.nbytes() + wk.nbytes() + wv.nbytes() + wo.nbytes() + w_gate.nbytes() +
        w_up.nbytes() + w_down.nbytes() + router.nbytes() + shortconv_in.nbytes() +
        shortconv_out.nbytes() + mamba_in.nbytes() + mamba_out.nbytes() +
        mamba_fc1.nbytes() + mamba_fc2.nbytes();
    for (const CpuMatrix & matrix : gate_exps) total += matrix.nbytes();
    for (const CpuMatrix & matrix : up_exps) total += matrix.nbytes();
    for (const CpuMatrix & matrix : down_exps) total += matrix.nbytes();
    return total;
}

Json LlamaWeights::describe() const {
    Json out = Json::object();
    out["dtype"] = quantized ? "gguf_quantized" : "float32";
    out["quantized"] = quantized;
    out["tensors_bytes"] = nbytes;
    out["source_bytes"] = source_bytes;
    out["load_seconds"] = load_seconds;
    Json types = Json::object();
    for (const auto & entry : tensor_types) {
        types[entry.first] = entry.second;
    }
    out["tensor_types"] = types;
    out["output_tied"] = output_tied;
    out["rope_freqs_present"] = rope_freqs_present;
    out["layers"] = static_cast<int64_t>(layers.size());
    return out;
}

LlamaWeights load_llama_weights(const GgufModel & model, const ArchitectureSpec & spec,
                                bool quantized) {
    const int64_t started = monotonic_ns();
    LlamaWeights result;
    result.architecture = spec;
    result.quantized = quantized;

    auto load = [&](const std::string & name) {
        const TensorInfo & info = model.tensor(name);
        result.tensor_types[name] = info.type_name;
        return dequantize_tensor(model.tensor_bytes(name), info.type_name, info.shape);
    };

    auto load_matrix = [&](const std::string & name, int64_t rows, int64_t cols,
                           bool allow_float = false) {
        const TensorInfo & info = model.tensor(name);
        result.tensor_types[name] = info.type_name;
        if (info.shape.size() != 2 || static_cast<int64_t>(info.shape[0]) != cols ||
            static_cast<int64_t>(info.shape[1]) != rows) {
            throw UnsupportedModelError(name + " has an unexpected shape");
        }
        CpuMatrix matrix;
        matrix.rows = rows;
        matrix.cols = cols;
        CpuMatrixType type = CpuMatrixType::f32;
        const bool is_quantized = quantized_type(info.type_name, type);
        if (quantized && is_quantized) {
            matrix.type = type;
            const TensorView view = model.tensor_view(name);
            if (view.valid()) {
                matrix.mapped = view.data;
                matrix.mapped_size = view.size;
                matrix.mapped_owner = view.owner;
            } else {
                matrix.bytes = model.tensor_bytes(name);
            }
            if (rows <= 0 ||
                matrix.quantized_size() % static_cast<uint64_t>(rows) != 0) {
                throw UnsupportedModelError(name + " has an unaligned quantized row layout");
            }
            matrix.row_bytes = matrix.quantized_size() / static_cast<uint64_t>(rows);
        } else if (quantized && !allow_float) {
            throw UnsupportedModelError("the CPU quantized path does not implement type " +
                                        info.type_name + " for " + name);
        } else {
            matrix.f32 = dequantize_tensor(model.tensor_bytes(name), info.type_name, info.shape);
            if (matrix.f32.size() != static_cast<size_t>(rows * cols)) {
                throw UnsupportedModelError(name + " has an unexpected element count");
            }
        }
        return matrix;
    };

    auto load_experts = [&](const std::string & name, int64_t rows, int64_t cols,
                            int64_t experts) {
        const TensorInfo & info = model.tensor(name);
        result.tensor_types[name] = info.type_name;
        if (info.shape.size() != 3 || static_cast<int64_t>(info.shape[0]) != cols ||
            static_cast<int64_t>(info.shape[1]) != rows ||
            static_cast<int64_t>(info.shape[2]) != experts) {
            throw UnsupportedModelError(name + " has an unexpected expert shape");
        }
        std::vector<CpuMatrix> out;
        out.reserve(static_cast<size_t>(experts));
        CpuMatrixType type = CpuMatrixType::f32;
        const bool is_quantized = quantized_type(info.type_name, type);
        if (quantized && is_quantized) {
            const TensorView view = model.tensor_view(name);
            if (view.valid()) {
                if (view.size % static_cast<uint64_t>(experts) != 0) {
                    throw UnsupportedModelError(name + " has an unaligned expert layout");
                }
                const uint64_t per_expert = view.size / static_cast<uint64_t>(experts);
                for (int64_t expert = 0; expert < experts; ++expert) {
                    CpuMatrix matrix;
                    matrix.type = type;
                    matrix.rows = rows;
                    matrix.cols = cols;
                    matrix.mapped = view.data + expert * per_expert;
                    matrix.mapped_size = per_expert;
                    matrix.mapped_owner = view.owner;
                    if (per_expert % static_cast<uint64_t>(rows) != 0) {
                        throw UnsupportedModelError(name +
                                                    " has an unaligned quantized expert row layout");
                    }
                    matrix.row_bytes = per_expert / static_cast<uint64_t>(rows);
                    out.push_back(std::move(matrix));
                }
                return out;
            }
            const std::vector<uint8_t> bytes = model.tensor_bytes(name);
            if (bytes.size() % static_cast<size_t>(experts) != 0) {
                throw UnsupportedModelError(name + " has an unaligned expert layout");
            }
            const size_t per_expert = bytes.size() / static_cast<size_t>(experts);
            for (int64_t expert = 0; expert < experts; ++expert) {
                CpuMatrix matrix;
                matrix.type = type;
                matrix.rows = rows;
                matrix.cols = cols;
                matrix.bytes.assign(
                    bytes.begin() + static_cast<std::ptrdiff_t>(expert * per_expert),
                    bytes.begin() + static_cast<std::ptrdiff_t>((expert + 1) * per_expert));
                matrix.row_bytes = per_expert / static_cast<size_t>(rows);
                out.push_back(std::move(matrix));
            }
            return out;
        }
        const std::vector<uint8_t> bytes = model.tensor_bytes(name);
        const std::vector<float> values =
            dequantize_tensor(bytes, info.type_name, info.shape);
        const size_t per_expert = static_cast<size_t>(rows * cols);
        if (values.size() != per_expert * static_cast<size_t>(experts)) {
            throw UnsupportedModelError(name + " has an unexpected expert element count");
        }
        for (int64_t expert = 0; expert < experts; ++expert) {
            CpuMatrix matrix;
            matrix.rows = rows;
            matrix.cols = cols;
            matrix.f32.assign(
                values.begin() + static_cast<std::ptrdiff_t>(expert * per_expert),
                values.begin() + static_cast<std::ptrdiff_t>((expert + 1) * per_expert));
            out.push_back(std::move(matrix));
        }
        return out;
    };

    const int64_t n_embd = spec.embedding_length;
    const int64_t n_ff = spec.feed_forward_length;
    const int64_t vocab = spec.vocab_size;

    result.token_embd = load_matrix("token_embd.weight", vocab, n_embd);
    const std::string output_norm_name =
        (spec.architecture == "lfm2" || spec.architecture == "lfm2moe") ? "token_embd_norm.weight" : "output_norm.weight";
    result.output_norm = load(output_norm_name);
    if (result.output_norm.size() != static_cast<size_t>(n_embd)) {
        throw UnsupportedModelError(output_norm_name + " has an unexpected shape");
    }
    if (spec.architecture == "mamba3") {
        const int64_t d_state = spec.mamba_d_state;
        const int64_t d_inner = spec.mamba_d_inner;
        const int64_t headdim = spec.mamba_headdim;
        const int64_t nheads = spec.mamba_nheads;
        const int64_t rank = spec.mamba_mimo_rank;
        const int64_t ffn_inner = spec.mamba_ffn_inner;
        for (int64_t layer = 0; layer < spec.block_count; ++layer) {
            const std::string prefix =
            "blk." + std::to_string(spec.layer_offset + layer) + ".";
            LayerWeights weights;
            weights.mamba_norm = load(prefix + "norm.weight");
            weights.mamba_norm2 = load(prefix + "norm2.weight");
            weights.mamba_in = load_matrix(prefix + "mixer.in_proj.weight",
                                           spec.mamba_d_in_proj(), n_embd);
            weights.mamba_out = load_matrix(prefix + "mixer.out_proj.weight", n_embd,
                                            d_inner);
            weights.mamba_dt_bias = load(prefix + "mixer.dt_bias");
            weights.mamba_B_bias = load(prefix + "mixer.B_bias");
            weights.mamba_C_bias = load(prefix + "mixer.C_bias");
            weights.mamba_B_norm = load(prefix + "mixer.B_norm.weight");
            weights.mamba_C_norm = load(prefix + "mixer.C_norm.weight");
            weights.mamba_mimo_x = load(prefix + "mixer.mimo_x");
            weights.mamba_mimo_z = load(prefix + "mixer.mimo_z");
            weights.mamba_mimo_o = load(prefix + "mixer.mimo_o");
            weights.mamba_D = load(prefix + "mixer.D");
            weights.mamba_fc1 = load_matrix(prefix + "mlp.fc1.weight", 2 * ffn_inner,
                                            n_embd);
            weights.mamba_fc2 = load_matrix(prefix + "mlp.fc2.weight", n_embd, ffn_inner);
            if (weights.mamba_norm.size() != static_cast<size_t>(n_embd) ||
                weights.mamba_norm2.size() != static_cast<size_t>(n_embd) ||
                weights.mamba_dt_bias.size() != static_cast<size_t>(nheads) ||
                weights.mamba_D.size() != static_cast<size_t>(nheads) ||
                weights.mamba_B_bias.size() !=
                    static_cast<size_t>(nheads * rank * d_state) ||
                weights.mamba_C_bias.size() !=
                    static_cast<size_t>(nheads * rank * d_state) ||
                weights.mamba_B_norm.size() != static_cast<size_t>(d_state) ||
                weights.mamba_C_norm.size() != static_cast<size_t>(d_state) ||
                weights.mamba_mimo_x.size() !=
                    static_cast<size_t>(nheads * rank * headdim) ||
                weights.mamba_mimo_z.size() !=
                    static_cast<size_t>(nheads * rank * headdim) ||
                weights.mamba_mimo_o.size() !=
                    static_cast<size_t>(nheads * rank * headdim)) {
                throw UnsupportedModelError("layer " + std::to_string(layer) +
                                            " has unexpected Mamba-3 tensor shapes");
            }
            result.layers.push_back(std::move(weights));
        }
        if (model.has_tensor("output.weight")) {
            result.output_storage = load_matrix("output.weight", vocab, n_embd);
            result.output_tied = false;
        } else {
            result.output_tied = spec.mamba_tied_embeddings;
        }
        result.source_bytes = model.tensor_bytes_total();
        result.nbytes = result.token_embd.nbytes() + result.output_storage.nbytes() +
                        result.output_norm.size() * sizeof(float);
        for (const auto & layer : result.layers) {
            result.nbytes += layer.nbytes();
        }
        result.load_seconds = static_cast<double>(monotonic_ns() - started) / 1e9;
        return result;
    }
    if (model.has_tensor("rope_freqs.weight")) {
        result.rope_freqs = load("rope_freqs.weight");
        const size_t expected = static_cast<size_t>(spec.rope_dimension_count / 2);
        if (result.rope_freqs.size() < expected) {
            throw UnsupportedModelError("rope_freqs.weight has fewer entries than rope_dimension_count/2");
        }
        result.rope_freqs.resize(expected);
        for (float value : result.rope_freqs) {
            if (!std::isfinite(value) || value == 0.0f) {
                throw UnsupportedModelError(
                    "rope_freqs.weight contains non-finite or zero frequency factors");
            }
        }
        result.rope_freqs_present = true;
    }

    for (int64_t layer = 0; layer < spec.block_count; ++layer) {
        const std::string prefix =
            "blk." + std::to_string(spec.layer_offset + layer) + ".";
        const int64_t q_heads = spec.head_count[static_cast<size_t>(layer)];
        const int64_t kv_heads = spec.head_count_kv[static_cast<size_t>(layer)];
        const int64_t q_dim = q_heads * spec.key_length;
        const int64_t kv_dim = kv_heads * spec.value_length;
        LayerWeights weights;
        weights.attn_norm = load(prefix + "attn_norm.weight");
        weights.ffn_norm = load(prefix + "ffn_norm.weight");
        if (kv_heads == 0) {
            if (spec.shortconv_l_cache <= 0) {
                throw UnsupportedModelError("layer " + std::to_string(layer) +
                                            " has kv_heads=0 but no shortconv cache");
            }
            weights.shortconv_in =
                load_matrix(prefix + "shortconv.in_proj.weight", 3 * n_embd, n_embd);
            weights.shortconv_out =
                load_matrix(prefix + "shortconv.out_proj.weight", n_embd, n_embd);
            weights.shortconv_taps = load(prefix + "shortconv.conv.weight");
            if (weights.shortconv_taps.size() !=
                static_cast<size_t>(spec.shortconv_l_cache * n_embd)) {
                throw UnsupportedModelError(prefix + "shortconv.conv.weight has an unexpected size");
            }
        } else {
            weights.wq = load_matrix(prefix + "attn_q.weight", q_dim, n_embd);
            weights.wk = load_matrix(prefix + "attn_k.weight", kv_dim, n_embd);
            weights.wv = load_matrix(prefix + "attn_v.weight", kv_dim, n_embd);
            if (model.has_tensor(prefix + "attn_q.bias")) {
                weights.bq = load(prefix + "attn_q.bias");
            }
            if (model.has_tensor(prefix + "attn_k.bias")) {
                weights.bk = load(prefix + "attn_k.bias");
            }
            if (model.has_tensor(prefix + "attn_v.bias")) {
                weights.bv = load(prefix + "attn_v.bias");
            }
            if (model.has_tensor(prefix + "attn_q_norm.weight")) {
                weights.q_norm = load(prefix + "attn_q_norm.weight");
            }
            if (model.has_tensor(prefix + "attn_k_norm.weight")) {
                weights.k_norm = load(prefix + "attn_k_norm.weight");
            }
            weights.wo = load_matrix(prefix + "attn_output.weight", n_embd, q_dim);
        }
        if (model.has_tensor(prefix + "post_attention_norm.weight")) {
            weights.post_attention_norm = load(prefix + "post_attention_norm.weight");
        }
        if (model.has_tensor(prefix + "post_ffw_norm.weight")) {
            weights.post_ffw_norm = load(prefix + "post_ffw_norm.weight");
        }
        if (spec.is_moe_layer(layer)) {
            weights.expert_count = spec.expert_count;
            weights.expert_used = spec.expert_used_count;
            weights.moe_norm_weights = spec.moe_norm_weights;
            const int64_t expert_ff = spec.expert_feed_forward_length > 0
                                          ? spec.expert_feed_forward_length
                                          : n_ff;
            weights.router =
                load_matrix(prefix + "ffn_gate_inp.weight", weights.expert_count, n_embd,
                            true);
            if (model.has_tensor(prefix + "exp_probs_b.bias")) {
                weights.router_bias = load(prefix + "exp_probs_b.bias");
                if (weights.router_bias.size() !=
                    static_cast<size_t>(weights.expert_count)) {
                    throw UnsupportedModelError(prefix +
                                                "exp_probs_b.bias has an unexpected size");
                }
            }
            if (model.has_tensor(prefix + "ffn_gate_exps.weight")) {
                weights.gate_exps = load_experts(prefix + "ffn_gate_exps.weight", expert_ff,
                                                 n_embd, weights.expert_count);
                weights.up_exps = load_experts(prefix + "ffn_up_exps.weight", expert_ff,
                                               n_embd, weights.expert_count);
                weights.down_exps = load_experts(prefix + "ffn_down_exps.weight", n_embd,
                                                 expert_ff, weights.expert_count);
            } else {
                for (int64_t expert = 0; expert < weights.expert_count; ++expert) {
                    const std::string expert_prefix =
                        prefix + "ffn_gate." + std::to_string(expert) + ".weight";
                    weights.gate_exps.push_back(
                        load_matrix(expert_prefix, expert_ff, n_embd, true));
                    weights.up_exps.push_back(load_matrix(
                        prefix + "ffn_up." + std::to_string(expert) + ".weight", expert_ff,
                        n_embd, true));
                    weights.down_exps.push_back(load_matrix(
                        prefix + "ffn_down." + std::to_string(expert) + ".weight", n_embd,
                        expert_ff, true));
                }
            }
        } else {
            weights.w_gate = load_matrix(prefix + "ffn_gate.weight", n_ff, n_embd);
            weights.w_up = load_matrix(prefix + "ffn_up.weight", n_ff, n_embd);
            weights.w_down = load_matrix(prefix + "ffn_down.weight", n_embd, n_ff);
        }
        if (weights.attn_norm.size() != static_cast<size_t>(n_embd) ||
            weights.ffn_norm.size() != static_cast<size_t>(n_embd) ||
            (!weights.post_attention_norm.empty() &&
             weights.post_attention_norm.size() != static_cast<size_t>(n_embd)) ||
            (!weights.post_ffw_norm.empty() &&
             weights.post_ffw_norm.size() != static_cast<size_t>(n_embd))) {
            throw UnsupportedModelError("layer " + std::to_string(layer) +
                                        " norm shapes do not match the architecture");
        }
        if ((!weights.bq.empty() && weights.bq.size() != static_cast<size_t>(q_dim)) ||
            (!weights.bk.empty() && weights.bk.size() != static_cast<size_t>(kv_dim)) ||
            (!weights.bv.empty() && weights.bv.size() != static_cast<size_t>(kv_dim)) ||
            (!weights.q_norm.empty() &&
             weights.q_norm.size() != static_cast<size_t>(spec.key_length) &&
             weights.q_norm.size() != static_cast<size_t>(q_dim)) ||
            (!weights.k_norm.empty() &&
             weights.k_norm.size() != static_cast<size_t>(spec.key_length) &&
             weights.k_norm.size() != static_cast<size_t>(kv_dim))) {
            throw UnsupportedModelError("layer " + std::to_string(layer) +
                                        " attention bias shapes do not match the architecture");
        }
        result.layers.push_back(std::move(weights));
    }
    if (model.has_tensor("output.weight")) {
        result.output_storage = load_matrix("output.weight", vocab, n_embd);
        result.output_tied = false;
    } else {
        result.output_tied = true;
    }

    result.source_bytes = model.tensor_bytes_total();
    result.nbytes = result.token_embd.nbytes() + result.output_storage.nbytes() +
                    result.output_norm.size() * sizeof(float) +
                    result.rope_freqs.size() * sizeof(float);
    for (const auto & layer : result.layers) {
        result.nbytes += layer.nbytes();
    }
    result.load_seconds = static_cast<double>(monotonic_ns() - started) / 1e9;
    return result;
}

void matvec(const std::vector<float> & matrix, int64_t rows, int64_t cols,
            const std::vector<float> & vector, std::vector<float> & out) {
    out.assign(static_cast<size_t>(rows), 0.0f);
    for (int64_t row = 0; row < rows; ++row) {
        const float * weights = matrix.data() + row * cols;
        float sum = 0.0f;
        for (int64_t col = 0; col < cols; ++col) {
            sum += weights[col] * vector[static_cast<size_t>(col)];
        }
        out[static_cast<size_t>(row)] = sum;
    }
}

void matmul(const std::vector<float> & matrix, int64_t rows, int64_t cols,
            const std::vector<float> & input, int64_t tokens, std::vector<float> & out) {
    out.assign(static_cast<size_t>(tokens * rows), 0.0f);
    std::vector<float> sums(static_cast<size_t>(tokens));
    for (int64_t row = 0; row < rows; ++row) {
        const float * weights = matrix.data() + row * cols;
        std::fill(sums.begin(), sums.end(), 0.0f);
        for (int64_t col = 0; col < cols; ++col) {
            const float weight = weights[col];
            if (weight == 0.0f) {
                continue;
            }
            for (int64_t token = 0; token < tokens; ++token) {
                sums[static_cast<size_t>(token)] +=
                    weight * input[static_cast<size_t>(token * cols + col)];
            }
        }
        for (int64_t token = 0; token < tokens; ++token) {
            out[static_cast<size_t>(token * rows + row)] = sums[static_cast<size_t>(token)];
        }
    }
}

void matmul(const CpuMatrix & matrix, const std::vector<float> & input, int64_t tokens,
            std::vector<float> & out) {
    out.resize(static_cast<size_t>(tokens * matrix.rows));
    if (tokens <= 0 || matrix.empty()) {
        return;
    }
    matrix.matmul(input.data(), tokens, out.data());
}

} // namespace ih
