#ifdef ENABLE_FP16
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#endif

// H4d: subgroup-per-row GEMV. The attribute pins eight lanes to one subgroup so
// each row can be reduced with sub_group_reduce_add and no local-memory barrier.
#ifdef cl_khr_subgroups
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#endif
#if defined(cl_intel_required_subgroup_size)
#define SG8 __attribute__((intel_reqd_sub_group_size(8)))
#define SG16 __attribute__((intel_reqd_sub_group_size(16)))
#define SG32 __attribute__((intel_reqd_sub_group_size(32)))
#else
#define SG8
#define SG16
#define SG32
#endif

static float rsqrt_local(float x) {
    return 1.0f / sqrt(x);
}

// Shared lane-level dot helpers for fused decode kernels.
static float ih_q4k_dot_lane(const __global uchar * base,
                             const __global float * xbase, const int cols,
                             const int within) {
    const int blocks = cols >> 8;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 144;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const float dmin = (float) vload_half(0, (const __global half *) (blk + 2));
        int sc[8];
        int mn[8];
        for (int j = 0; j < 4; ++j) {
            sc[j]     = (int) (blk[4 + j] & 0x3F);
            mn[j]     = (int) (blk[8 + j] & 0x3F);
            sc[j + 4] = (int) ((blk[12 + j] & 0x0F) | ((blk[4 + j] >> 2) & 0x30));
            mn[j + 4] = (int) ((blk[12 + j] >> 4)       | ((blk[8 + j] >> 2) & 0x30));
        }
        const __global uchar * qs = blk + 16;
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int even = pair * 2;
            const int odd = even + 1;
            const float scale0 = d * (float) sc[even];
            const float minv0 = dmin * (float) mn[even];
            const float scale1 = d * (float) sc[odd];
            const float minv1 = dmin * (float) mn[odd];
            const int4 packed = convert_int4(vload4(0, qs + pair * 32 + within));
            const int offset = b * 256 + pair * 64;
            const float4 xv0 = vload4(0, xbase + offset + within);
            const float4 xv1 = vload4(0, xbase + offset + 32 + within);
            const float dot0 = dot(convert_float4(packed & 0x0F), xv0);
            const float dot1 = dot(convert_float4((packed >> 4) & 0x0F), xv1);
            const float xsum0 = xv0.x + xv0.y + xv0.z + xv0.w;
            const float xsum1 = xv1.x + xv1.y + xv1.z + xv1.w;
            sum += scale0 * dot0 - minv0 * xsum0;
            sum += scale1 * dot1 - minv1 * xsum1;
        }
    }
    return sum;
}

static float ih_q6k_dot_lane(const __global uchar * base,
                             const __global float * xbase, const int cols,
                             const int within) {
    const int blocks = cols >> 8;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 210;
        const __global uchar * ql = blk;
        const __global uchar * qh = blk + 128;
        const __global char * scales = (const __global char *) (blk + 192);
        const float d = (float) vload_half(0, (const __global half *) (blk + 208));
        const int offset = b * 256;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int4 qh4 = convert_int4(vload4(0, qh + g * 32 + within));
            const int4 qlA = convert_int4(vload4(0, ql + (g * 2) * 32 + within));
            const int4 qlB = convert_int4(vload4(0, ql + (g * 2 + 1) * 32 + within));
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int s = g * 4 + t;
                const float scale = (within < 16) ? d * (float) scales[s * 2]
                                                  : d * (float) scales[s * 2 + 1];
                const int4 ql4 = (t & 1) ? qlB : qlA;
                const int4 low = (t & 2) ? (ql4 >> 4) : (ql4 & 0x0F);
                const int4 value = (low | (((qh4 >> (t * 2)) & 0x03) << 4)) - 32;
                const float4 xv = vload4(0, xbase + offset + s * 32 + within);
                sum += scale * dot(convert_float4(value), xv);
            }
        }
    }
    return sum;
}

__kernel void rmsnorm_f32(
        __global const float * x,
        __global const float * weight,
        __global float * out,
        const float epsilon,
        const int n) {
    const int row = (int) get_global_id(0);
    const int base = row * n;
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float value = x[base + i];
        sum += value * value;
    }
    const float scale = rsqrt_local(sum / (float) n + epsilon);
    for (int i = 0; i < n; ++i) {
        out[base + i] = x[base + i] * scale * weight[i];
    }
}

__kernel void add_f32(
        __global const float * a,
        __global const float * b,
        __global float * out,
        const int n) {
    const int index = (int) get_global_id(0);
    if (index < n) {
        out[index] = a[index] + b[index];
    }
}

__kernel void scale_f32(
        __global float * x,
        const float factor,
        const int n) {
    const int index = (int) get_global_id(0);
    if (index < n) {
        x[index] *= factor;
    }
}

// Copy one row of length cols from src[offset] to dst[0]. Used by the
// last-logits output projection so the single-row decode GEMV can be reused
// without adding an x_offset argument to every decode kernel.
__kernel void copy_row_f32(
        __global const float * src,
        __global float * dst,
        const int offset,
        const int cols) {
    const int i = (int) get_global_id(0);
    if (i < cols) {
        dst[i] = src[offset + i];
    }
}

__kernel void axpy_f32(
        __global float * y,
        __global const float * x,
        const float alpha,
        const int n) {
    const int index = (int) get_global_id(0);
    if (index < n) {
        y[index] += alpha * x[index];
    }
}

__kernel void moe_weighted_sum_f32(
        __global float * out,
        __global const float * down,
        __global const float * weights,
        const int used,
        const int n) {
    const int index = (int) get_global_id(0);
    if (index < n) {
        float sum = 0.0f;
        for (int slot = 0; slot < used; ++slot) {
            sum += weights[slot] * down[(size_t) slot * n + index];
        }
        out[index] = sum;
    }
}

__kernel void moe_scatter_weighted_f32(
        __global float * out,
        __global const float * down,
        __global const float * weights,
        __global const int * token_ids,
        const int n_tokens,
        const int n) {
    const int index = (int) get_global_id(0);
    const int slot = (int) get_global_id(1);
    if (index < n && slot < n_tokens) {
        const size_t target = (size_t) token_ids[slot] * n + index;
        out[target] += weights[slot] * down[(size_t) slot * n + index];
    }
}

// G2.3: router softmax + top-k entirely on device. Writes expert ids and
// normalized weights per token so the host does not read router logits in
// decode. Ties keep the lower expert id, matching the CPU routing.
__kernel void moe_topk_f32(
        __global const float * logits,
        __global int * ids,
        __global float * weights,
        __global const float * bias,
        const int experts,
        const int topk,
        const int stride,
        const int norm_weights,
        const int gating_func,
        const int has_bias) {
    const int token = (int) get_global_id(0);
    const __global float * row = logits + (size_t) token * experts;
    float maximum = 0.0f;
    float total = 1.0f;
    if (gating_func != 2) {
        maximum = row[0];
        for (int e = 1; e < experts; ++e) {
            maximum = max(maximum, row[e]);
        }
        total = 0.0f;
        for (int e = 0; e < experts; ++e) {
            total += exp(row[e] - maximum);
        }
    }
    float values[8];
    int chosen[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        values[k] = -1.0e30f;
        chosen[k] = -1;
    }
    for (int e = 0; e < experts; ++e) {
        const float probability =
            gating_func == 2 ? 1.0f / (1.0f + exp(-row[e]))
                             : exp(row[e] - maximum) / total;
        const float selection =
            probability + (has_bias != 0 ? bias[e] : 0.0f);
        if (selection > values[topk - 1]) {
            int position = topk - 1;
            while (position > 0 && selection > values[position - 1]) {
                values[position] = values[position - 1];
                chosen[position] = chosen[position - 1];
                --position;
            }
            values[position] = selection;
            chosen[position] = e;
        }
    }
    float norm = 1.0f;
    if (norm_weights != 0) {
        norm = 0.0f;
        for (int k = 0; k < topk; ++k) {
            const int expert = chosen[k];
            const float probability =
                gating_func == 2 ? 1.0f / (1.0f + exp(-row[expert]))
                                 : exp(row[expert] - maximum) / total;
            values[k] = probability;
            norm += probability;
        }
        if (norm <= 0.0f) norm = 1.0f;
    } else {
        for (int k = 0; k < topk; ++k) {
            const int expert = chosen[k];
            values[k] = gating_func == 2
                            ? 1.0f / (1.0f + exp(-row[expert]))
                            : exp(row[expert] - maximum) / total;
        }
    }
    for (int k = 0; k < topk; ++k) {
        ids[(size_t) token * stride + k] = chosen[k];
        weights[(size_t) token * stride + k] = values[k] / norm;
    }
}

__kernel void zero_f32(
        __global float * x,
        const int n) {
    const int index = (int) get_global_id(0);
    if (index < n) {
        x[index] = 0.0f;
    }
}

__kernel void add_rmsnorm_f32(
        __global const float * a,
        __global const float * b,
        __global const float * weight,
        __global float * out_x,
        __global float * out_norm,
        const float epsilon,
        const int n) {
    const int row = (int) get_global_id(0);
    const int base = row * n;
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float value = a[base + i] + b[base + i];
        out_x[base + i] = value;
        sum += value * value;
    }
    const float scale = rsqrt_local(sum / (float) n + epsilon);
    for (int i = 0; i < n; ++i) {
        out_norm[base + i] = out_x[base + i] * scale * weight[i];
    }
}

#define RMSNORM_WG 128

// Workgroup-per-row variant for small n_embd. The scalar kernel leaves one
// work item doing all 576/2048 elements; this one spreads the sum and the
// normalisation across RMSNORM_WG lanes and shares the reduction in local
// memory. It is bit-compatible with the scalar reference within the gate
// tolerance, not bit-identical (different summation order).
__kernel void add_rmsnorm_f32_wg(
        __global const float * a,
        __global const float * b,
        __global const float * weight,
        __global float * out_x,
        __global float * out_norm,
        const float epsilon,
        const int n) {
    const int row = (int) get_group_id(0);
    const int lid = (int) get_local_id(0);
    const int lsize = (int) get_local_size(0);
    const int base = row * n;
    __local float scratch[RMSNORM_WG];
    float partial = 0.0f;
    for (int i = lid; i < n; i += lsize) {
        const float value = a[base + i] + b[base + i];
        out_x[base + i] = value;
        partial += value * value;
    }
    scratch[lid] = partial;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = lsize / 2; stride > 0; stride >>= 1) {
        if (lid < stride) {
            scratch[lid] += scratch[lid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float scale = rsqrt_local(scratch[0] / (float) n + epsilon);
    for (int i = lid; i < n; i += lsize) {
        out_norm[base + i] = out_x[base + i] * scale * weight[i];
    }
}

// Workgroup-per-row variant of rmsnorm for QK-norm (one row per head or one
// full Q/K vector). Spreading the sum and the normalisation across 128 lanes
// replaces the scalar per-row loop that dominated OLMoE decode.
__kernel void rmsnorm_f32_wg(
        __global const float * x,
        __global const float * weight,
        __global float * out,
        const float epsilon,
        const int n) {
    const int row = (int) get_group_id(0);
    const int lid = (int) get_local_id(0);
    const int lsize = (int) get_local_size(0);
    const int base = row * n;
    __local float scratch[RMSNORM_WG];
    float partial = 0.0f;
    for (int i = lid; i < n; i += lsize) {
        const float value = x[base + i];
        partial += value * value;
    }
    scratch[lid] = partial;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = lsize / 2; stride > 0; stride >>= 1) {
        if (lid < stride) {
            scratch[lid] += scratch[lid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float scale = rsqrt_local(scratch[0] / (float) n + epsilon);
    for (int i = lid; i < n; i += lsize) {
        out[base + i] = x[base + i] * scale * weight[i];
    }
}

__kernel void add_bias_f32(
        __global float * values,
        __global const float * bias,
        const int dim,
        const int count) {
    const int index = (int) get_global_id(0);
    if (index < count) {
        values[index] += bias[index % dim];
    }
}

__kernel void matvec_f32(
        __global const float * matrix, // [rows, cols]
        __global const float * vector, // [cols]
        __global float * out,          // [rows]
        const int cols) {
    const int row = (int) get_global_id(0);
    const int base = row * cols;
    float sum = 0.0f;
    for (int i = 0; i < cols; ++i) {
        sum += matrix[base + i] * vector[i];
    }
    out[row] = sum;
}

#ifdef ENABLE_FP16
// Per-tile dot products shared by the single-matrix and fused kernels. Each
// work item owns one weight row and up to eight tokens, so a quantised block is
// decoded once and reused across the tile. `sums` is a private array of
// Q*_BATCH_TILE entries.
static void dot_tile_q4k(const __global uchar * base, const __global float * x,
                         const int x_offset, const int cols, const int first,
                         const int count, float * sums) {
    const int blocks = cols >> 8;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 144;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const float dmin = (float) vload_half(0, (const __global half *) (blk + 2));
        int sc[8];
        int mn[8];
        for (int j = 0; j < 4; ++j) {
            sc[j]     = (int) (blk[4 + j] & 0x3F);
            mn[j]     = (int) (blk[8 + j] & 0x3F);
            sc[j + 4] = (int) ((blk[12 + j] & 0x0F) | ((blk[4 + j] >> 2) & 0x30));
            mn[j + 4] = (int) ((blk[12 + j] >> 4)       | ((blk[8 + j] >> 2) & 0x30));
        }
        const __global uchar * qs = blk + 16;
        for (int j = 0; j < 8; ++j) {
            const float scale = d * (float) sc[j];
            const float minv = dmin * (float) mn[j];
            const __global uchar * q = qs + (j >> 1) * 32;
            const int offset = b * 256 + j * 32;
            for (int i = 0; i < 32; ++i) {
                const int value = (j & 1) ? (q[i] >> 4) : (q[i] & 0x0F);
                const float weight = scale * (float) value - minv;
                for (int t = 0; t < count; ++t) {
                    sums[t] += weight * x[(size_t) (x_offset + first + t) * cols + offset + i];
                }
            }
        }
    }
}

static void dot_tile_q6k(const __global uchar * base, const __global float * x,
                         const int x_offset, const int cols, const int first,
                         const int count, float * sums) {
    const int blocks = cols >> 8;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 210;
        const __global uchar * ql = blk;
        const __global uchar * qh = blk + 128;
        const __global char * scales = (const __global char *) (blk + 192);
        const float d = (float) vload_half(0, (const __global half *) (blk + 208));
        const int offset = b * 256;
        for (int e = 0; e < 256; ++e) {
            const int s = e >> 5;
            const int within = e & 31;
            const int group = e >> 4;
            const int ql_index = (s >> 2) * 64 + (s & 1) * 32 + within;
            const int ql_value = (s & 2) ? ((ql[ql_index] >> 4) & 0x0F) : (ql[ql_index] & 0x0F);
            const int qh_index = (s >> 2) * 32 + within;
            const int qh_value = (qh[qh_index] >> ((s & 3) * 2)) & 0x03;
            const int value = (ql_value | (qh_value << 4)) - 32;
            const float weight = d * (float) scales[group] * (float) value;
            for (int t = 0; t < count; ++t) {
                sums[t] += weight * x[(size_t) (x_offset + first + t) * cols + offset + e];
            }
        }
    }
}


static void dot_tile_q8_0(const __global uchar * base, const __global float * x,
                          const int x_offset, const int cols, const int first,
                          const int count, float * sums) {
    const int blocks = cols >> 5;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 34;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const __global char * q = (const __global char *) (blk + 2);
        const int offset = b * 32;
        for (int t = 0; t < count; ++t) {
            const __global float * xrow = x + (size_t) (x_offset + first + t) * cols;
            float partial = 0.0f;
            for (int i = 0; i < 32; ++i) {
                partial += (float) q[i] * xrow[offset + i];
            }
            sums[t] += d * partial;
        }
    }
}

static void dot_tile_q5_0(const __global uchar * base, const __global float * x,
                          const int x_offset, const int cols, const int first,
                          const int count, float * sums) {
    const int blocks = cols >> 5;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 22;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const uint high = (uint) blk[2] | ((uint) blk[3] << 8) |
                          ((uint) blk[4] << 16) | ((uint) blk[5] << 24);
        const __global uchar * qs = blk + 6;
        const int offset = b * 32;
        for (int t = 0; t < count; ++t) {
            const __global float * xrow = x + (size_t) (x_offset + first + t) * cols;
            float partial = 0.0f;
            for (int i = 0; i < 16; ++i) {
                const int byte = qs[i];
                const int v0 = (byte & 0x0F) | (int) (((high >> i) & 1u) << 4);
                const int v1 = (byte >> 4) | (int) (((high >> (i + 16)) & 1u) << 4);
                partial += (float) (v0 - 16) * xrow[offset + i];
                partial += (float) (v1 - 16) * xrow[offset + 16 + i];
            }
            sums[t] += d * partial;
        }
    }
}

static void dot_tile_q5_1(const __global uchar * base, const __global float * x,
                          const int x_offset, const int cols, const int first,
                          const int count, float * sums) {
    const int blocks = cols >> 5;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 24;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const float m = (float) vload_half(0, (const __global half *) (blk + 2));
        const uint high = (uint) blk[4] | ((uint) blk[5] << 8) |
                          ((uint) blk[6] << 16) | ((uint) blk[7] << 24);
        const __global uchar * qs = blk + 8;
        const int offset = b * 32;
        for (int t = 0; t < count; ++t) {
            const __global float * xrow = x + (size_t) (x_offset + first + t) * cols;
            float partial = 0.0f;
            for (int i = 0; i < 16; ++i) {
                const int byte = qs[i];
                const int v0 = (byte & 0x0F) | (int) (((high >> i) & 1u) << 4);
                const int v1 = (byte >> 4) | (int) (((high >> (i + 16)) & 1u) << 4);
                partial += (d * (float) v0 + m) * xrow[offset + i];
                partial += (d * (float) v1 + m) * xrow[offset + 16 + i];
            }
            sums[t] += partial;
        }
    }
}

static void dot_tile_q4_0(const __global uchar * base, const __global float * x,
                          const int x_offset, const int cols, const int first,
                          const int count, float * sums) {
    const int blocks = cols >> 5;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 18;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const __global uchar * qs = blk + 2;
        const int offset = b * 32;
        for (int t = 0; t < count; ++t) {
            const __global float * xrow = x + (size_t) (x_offset + first + t) * cols;
            float partial = 0.0f;
            for (int i = 0; i < 16; ++i) {
                const int byte = qs[i];
                partial += (float) ((byte & 0x0F) - 8) * xrow[offset + i];
                partial += (float) ((byte >> 4) - 8) * xrow[offset + 16 + i];
            }
            sums[t] += d * partial;
        }
    }
}

static void dot_tile_q4_1(const __global uchar * base, const __global float * x,
                          const int x_offset, const int cols, const int first,
                          const int count, float * sums) {
    const int blocks = cols >> 5;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 20;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const float m = (float) vload_half(0, (const __global half *) (blk + 2));
        const __global uchar * qs = blk + 4;
        const int offset = b * 32;
        for (int t = 0; t < count; ++t) {
            const __global float * xrow = x + (size_t) (x_offset + first + t) * cols;
            float partial = 0.0f;
            for (int i = 0; i < 16; ++i) {
                const int byte = qs[i];
                partial += (d * (float) (byte & 0x0F) + m) * xrow[offset + i];
                partial += (d * (float) (byte >> 4) + m) * xrow[offset + 16 + i];
            }
            sums[t] += partial;
        }
    }
}

__kernel void matvec_f32_vec(
        __global const float * matrix,
        __global const float * x,
        __global float * out,
        const int cols) {
    const int row = (int) get_global_id(0);
    const int base = row * cols;
    float sum = 0.0f;
    int i = 0;
    for (; i + 4 <= cols; i += 4) {
        sum += dot(vload4(0, matrix + base + i), vload4(0, x + i));
    }
    for (; i < cols; ++i) {
        sum += matrix[base + i] * x[i];
    }
    out[row] = sum;
}

__kernel void matvec_f32_batch_vec(
        __global const float * matrix,
        __global const float * x,
        __global float * out,
        const int cols,
        const int x_offset) {
    const int row = (int) get_global_id(0);
    const int token = (int) get_global_id(1);
    const int rows = (int) get_global_size(0);
    const __global float * xrow = x + (size_t) (x_offset + token) * cols;
    const int base = row * cols;
    float sum = 0.0f;
    int i = 0;
    for (; i + 4 <= cols; i += 4) {
        sum += dot(vload4(0, matrix + base + i), vload4(0, xrow + i));
    }
    for (; i < cols; ++i) {
        sum += matrix[base + i] * xrow[i];
    }
    out[(size_t) token * rows + row] = sum;
}

__kernel void matvec_f32_batch(
        __global const float * matrix, // [rows, cols]
        __global const float * x,      // [tokens, cols]
        __global float * out,          // [tokens, rows]
        const int cols,
        const int x_offset) {
    const int row = (int) get_global_id(0);
    const int token = (int) get_global_id(1);
    const int rows = (int) get_global_size(0);
    const __global float * xrow = x + (size_t) (x_offset + token) * cols;
    const int base = row * cols;
    float sum = 0.0f;
    for (int i = 0; i < cols; ++i) {
        sum += matrix[base + i] * xrow[i];
    }
    out[(size_t) token * rows + row] = sum;
}

__kernel void matvec_q4k_f32(
        __global const uchar * weights, // [rows, blocks, 144]
        __global const float * x,       // [cols]
        __global float * out,           // [rows]
        const int cols) {
    const int row = (int) get_global_id(0);
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) row * blocks * 144;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 144;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const float dmin = (float) vload_half(0, (const __global half *) (blk + 2));
        int sc[8];
        int mn[8];
        for (int j = 0; j < 4; ++j) {
            sc[j]     = (int) (blk[4 + j] & 0x3F);
            mn[j]     = (int) (blk[8 + j] & 0x3F);
            sc[j + 4] = (int) ((blk[12 + j] & 0x0F) | ((blk[4 + j] >> 2) & 0x30));
            mn[j + 4] = (int) ((blk[12 + j] >> 4)       | ((blk[8 + j] >> 2) & 0x30));
        }
        const __global uchar * qs = blk + 16;
        for (int j = 0; j < 8; ++j) {
            const float scale = d * (float) sc[j];
            const float minv = dmin * (float) mn[j];
            const __global uchar * q = qs + (j >> 1) * 32;
            const int offset = b * 256 + j * 32;
            for (int i = 0; i < 32; ++i) {
                const int value = (j & 1) ? (q[i] >> 4) : (q[i] & 0x0F);
                sum += (scale * (float) value - minv) * x[offset + i];
            }
        }
    }
    out[row] = sum;
}

__kernel void matvec_q6k_f32(
        __global const uchar * weights, // [rows, blocks, 210]
        __global const float * x,       // [cols]
        __global float * out,           // [rows]
        const int cols) {
    const int row = (int) get_global_id(0);
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) row * blocks * 210;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 210;
        const __global uchar * ql = blk;
        const __global uchar * qh = blk + 128;
        const __global char * scales = (const __global char *) (blk + 192);
        const float d = (float) vload_half(0, (const __global half *) (blk + 208));
        const int offset = b * 256;
        for (int e = 0; e < 256; ++e) {
            const int s = e >> 5;
            const int within = e & 31;
            const int group = e >> 4;
            const int ql_index = (s >> 2) * 64 + (s & 1) * 32 + within;
            const int ql_value = (s & 2) ? ((ql[ql_index] >> 4) & 0x0F) : (ql[ql_index] & 0x0F);
            const int qh_index = (s >> 2) * 32 + within;
            const int qh_value = (qh[qh_index] >> ((s & 3) * 2)) & 0x03;
            const int value = (ql_value | (qh_value << 4)) - 32;
            sum += d * (float) scales[group] * (float) value * x[offset + e];
        }
    }
    out[row] = sum;
}

__kernel void matvec_q8_0_f32(
        __global const uchar * weights, // [rows, blocks, 34]
        __global const float * x,       // [cols]
        __global float * out,           // [rows]
        const int cols) {
    const int row = (int) get_global_id(0);
    const int blocks = cols >> 5;
    const __global uchar * base = weights + (size_t) row * blocks * 34;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 34;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const __global char * q = (const __global char *) (blk + 2);
        const int offset = b * 32;
        for (int i = 0; i < 32; ++i) {
            sum += d * (float) q[i] * x[offset + i];
        }
    }
    out[row] = sum;
}

__kernel void matvec_q8_0_batch(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int x_offset) {
    const int row = (int) get_global_id(0);
    const int t = (int) get_global_id(1);
    const int rows = (int) get_global_size(0);
    const int blocks = cols >> 5;
    const __global uchar * base = weights + (size_t) row * blocks * 34;
    const __global float * xrow = x + (size_t) (x_offset + t) * cols;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 34;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const __global char * q = (const __global char *) (blk + 2);
        const int offset = b * 32;
        for (int i = 0; i < 32; ++i) {
            sum += d * (float) q[i] * xrow[offset + i];
        }
    }
    out[(size_t) t * rows + row] = sum;
}

// H4c decode variant for Q8_0: one work item per row, four elements per
// iteration. The packed int8 block is loaded as int4 and converted once, so the
// scalar byte-at-a-time loop becomes four float4 dot products per block.
__kernel void matvec_q8_0_decode_vec(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols) {
    const int row = (int) get_global_id(0);
    const int blocks = cols >> 5;
    const __global uchar * base = weights + (size_t) row * blocks * 34;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 34;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const __global char * q = (const __global char *) (blk + 2);
        const int offset = b * 32;
        float partial0 = 0.0f;
        float partial1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; i += 8) {
            const int4 packed0 = convert_int4(vload4(0, q + i));
            const int4 packed1 = convert_int4(vload4(0, q + i + 4));
            partial0 += dot(convert_float4(packed0), vload4(0, x + offset + i));
            partial1 += dot(convert_float4(packed1), vload4(0, x + offset + i + 4));
        }
        sum += d * (partial0 + partial1);
    }
    out[row] = sum;
}

#ifdef cl_khr_subgroups
// H4d subgroup variant for Q8_0: eight lanes own one row and each lane decodes
// four consecutive elements of every 32-element block, so the q bytes are read
// coalesced across the subgroup. The row sum is a subgroup reduction.
SG8
__kernel void matvec_q8_0_decode_sg8(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int rows) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    if (row >= rows) return;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int blocks = cols >> 5;
    const __global uchar * base = weights + (size_t) row * blocks * 34;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 34;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const __global char * q = (const __global char *) (blk + 2);
        const int4 packed = convert_int4(vload4(0, q + within));
        const float4 xv = vload4(0, x + b * 32 + within);
        sum += d * dot(convert_float4(packed), xv);
    }
    const float total = sub_group_reduce_add(sum);
    if (lane == 0) {
        out[row] = total;
    }
}

// G2.2: two-to-eight token decode sharing one read of each weight block.
// Each subgroup owns a row; the block is decoded once and applied to every
// token vector, so a 7B model reads its weights once for the whole batch.
SG8


#endif

#define Q8_0_BATCH_TILE 8

__kernel void matvec_q8_0_batch_t8(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int x_offset,
        const int tokens) {
    const int row = (int) get_global_id(0);
    const int tile = (int) get_global_id(1);
    const int rows = (int) get_global_size(0);
    const int first = tile * Q8_0_BATCH_TILE;
    const int count = min(Q8_0_BATCH_TILE, tokens - first);
    if (count <= 0) {
        return;
    }
    const int blocks = cols >> 5;
    const __global uchar * base = weights + (size_t) row * blocks * 34;
    float sums[Q8_0_BATCH_TILE];
    for (int j = 0; j < Q8_0_BATCH_TILE; ++j) {
        sums[j] = 0.0f;
    }
    dot_tile_q8_0(base, x, x_offset, cols, first, count, sums);
    for (int j = 0; j < count; ++j) {
        out[(size_t) (first + j) * rows + row] = sums[j];
    }
}

__kernel void embedding_q8_0_f32(
        __global const uchar * weights, // [vocab, blocks, 34]
        __global const int * tokens,
        __global float * out,           // [tokens, n_embd]
        const int n_embd) {
    const int t = (int) get_global_id(0);
    const int b = (int) get_global_id(1);
    const int blocks = n_embd >> 5;
    const __global uchar * blk = weights + ((size_t) tokens[t] * blocks + b) * 34;
    const float d = (float) vload_half(0, (const __global half *) blk);
    const __global char * q = (const __global char *) (blk + 2);
    const int base = t * n_embd + b * 32;
    for (int i = 0; i < 32; ++i) {
        out[base + i] = d * (float) q[i];
    }
}

__kernel void matvec_q5_0_f32(
        __global const uchar * weights, // [rows, blocks, 22]
        __global const float * x,       // [cols]
        __global float * out,           // [rows]
        const int cols) {
    const int row = (int) get_global_id(0);
    const int blocks = cols >> 5;
    const __global uchar * base = weights + (size_t) row * blocks * 22;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 22;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const uint high = (uint) blk[2] | ((uint) blk[3] << 8) |
                          ((uint) blk[4] << 16) | ((uint) blk[5] << 24);
        const __global uchar * qs = blk + 6;
        const int offset = b * 32;
        for (int i = 0; i < 16; ++i) {
            const int byte = qs[i];
            const int v0 = (byte & 0x0F) | (int) (((high >> i) & 1u) << 4);
            const int v1 = (byte >> 4) | (int) (((high >> (i + 16)) & 1u) << 4);
            sum += d * (float) (v0 - 16) * x[offset + i];
            sum += d * (float) (v1 - 16) * x[offset + 16 + i];
        }
    }
    out[row] = sum;
}

__kernel void matvec_q5_0_batch(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int x_offset) {
    const int row = (int) get_global_id(0);
    const int t = (int) get_global_id(1);
    const int rows = (int) get_global_size(0);
    const int blocks = cols >> 5;
    const __global uchar * base = weights + (size_t) row * blocks * 22;
    const __global float * xrow = x + (size_t) (x_offset + t) * cols;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 22;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const uint high = (uint) blk[2] | ((uint) blk[3] << 8) |
                          ((uint) blk[4] << 16) | ((uint) blk[5] << 24);
        const __global uchar * qs = blk + 6;
        const int offset = b * 32;
        for (int i = 0; i < 16; ++i) {
            const int byte = qs[i];
            const int v0 = (byte & 0x0F) | (int) (((high >> i) & 1u) << 4);
            const int v1 = (byte >> 4) | (int) (((high >> (i + 16)) & 1u) << 4);
            sum += d * (float) (v0 - 16) * xrow[offset + i];
            sum += d * (float) (v1 - 16) * xrow[offset + 16 + i];
        }
    }
    out[(size_t) t * rows + row] = sum;
}

#define Q5_0_BATCH_TILE 8

__kernel void matvec_q5_0_batch_t8(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int x_offset,
        const int tokens) {
    const int row = (int) get_global_id(0);
    const int tile = (int) get_global_id(1);
    const int rows = (int) get_global_size(0);
    const int first = tile * Q5_0_BATCH_TILE;
    const int count = min(Q5_0_BATCH_TILE, tokens - first);
    if (count <= 0) {
        return;
    }
    const int blocks = cols >> 5;
    const __global uchar * base = weights + (size_t) row * blocks * 22;
    float sums[Q5_0_BATCH_TILE];
    for (int j = 0; j < Q5_0_BATCH_TILE; ++j) {
        sums[j] = 0.0f;
    }
    dot_tile_q5_0(base, x, x_offset, cols, first, count, sums);
    for (int j = 0; j < count; ++j) {
        out[(size_t) (first + j) * rows + row] = sums[j];
    }
}

__kernel void embedding_q5_0_f32(
        __global const uchar * weights, // [vocab, blocks, 22]
        __global const int * tokens,
        __global float * out,           // [tokens, n_embd]
        const int n_embd) {
    const int t = (int) get_global_id(0);
    const int b = (int) get_global_id(1);
    const int blocks = n_embd >> 5;
    const __global uchar * blk = weights + ((size_t) tokens[t] * blocks + b) * 22;
    const float d = (float) vload_half(0, (const __global half *) blk);
    const uint high = (uint) blk[2] | ((uint) blk[3] << 8) |
                      ((uint) blk[4] << 16) | ((uint) blk[5] << 24);
    const __global uchar * qs = blk + 6;
    const int base = t * n_embd + b * 32;
    for (int i = 0; i < 16; ++i) {
        const int byte = qs[i];
        const int v0 = (byte & 0x0F) | (int) (((high >> i) & 1u) << 4);
        const int v1 = (byte >> 4) | (int) (((high >> (i + 16)) & 1u) << 4);
        out[base + i] = d * (float) (v0 - 16);
        out[base + 16 + i] = d * (float) (v1 - 16);
    }
}

__kernel void matvec_q5_1_f32(
        __global const uchar * weights, // [rows, blocks, 24]
        __global const float * x,       // [cols]
        __global float * out,           // [rows]
        const int cols) {
    const int row = (int) get_global_id(0);
    const int blocks = cols >> 5;
    const __global uchar * base = weights + (size_t) row * blocks * 24;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 24;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const float m = (float) vload_half(0, (const __global half *) (blk + 2));
        const uint high = (uint) blk[4] | ((uint) blk[5] << 8) |
                          ((uint) blk[6] << 16) | ((uint) blk[7] << 24);
        const __global uchar * qs = blk + 8;
        const int offset = b * 32;
        for (int i = 0; i < 16; ++i) {
            const int byte = qs[i];
            const int v0 = (byte & 0x0F) | (int) (((high >> i) & 1u) << 4);
            const int v1 = (byte >> 4) | (int) (((high >> (i + 16)) & 1u) << 4);
            sum += (d * (float) v0 + m) * x[offset + i];
            sum += (d * (float) v1 + m) * x[offset + 16 + i];
        }
    }
    out[row] = sum;
}

__kernel void matvec_q5_1_batch(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int x_offset) {
    const int row = (int) get_global_id(0);
    const int t = (int) get_global_id(1);
    const int rows = (int) get_global_size(0);
    const int blocks = cols >> 5;
    const __global uchar * base = weights + (size_t) row * blocks * 24;
    const __global float * xrow = x + (size_t) (x_offset + t) * cols;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 24;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const float m = (float) vload_half(0, (const __global half *) (blk + 2));
        const uint high = (uint) blk[4] | ((uint) blk[5] << 8) |
                          ((uint) blk[6] << 16) | ((uint) blk[7] << 24);
        const __global uchar * qs = blk + 8;
        const int offset = b * 32;
        for (int i = 0; i < 16; ++i) {
            const int byte = qs[i];
            const int v0 = (byte & 0x0F) | (int) (((high >> i) & 1u) << 4);
            const int v1 = (byte >> 4) | (int) (((high >> (i + 16)) & 1u) << 4);
            sum += (d * (float) v0 + m) * xrow[offset + i];
            sum += (d * (float) v1 + m) * xrow[offset + 16 + i];
        }
    }
    out[(size_t) t * rows + row] = sum;
}

#define Q5_1_BATCH_TILE 8

__kernel void matvec_q5_1_batch_t8(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int x_offset,
        const int tokens) {
    const int row = (int) get_global_id(0);
    const int tile = (int) get_global_id(1);
    const int rows = (int) get_global_size(0);
    const int first = tile * Q5_1_BATCH_TILE;
    const int count = min(Q5_1_BATCH_TILE, tokens - first);
    if (count <= 0) {
        return;
    }
    const int blocks = cols >> 5;
    const __global uchar * base = weights + (size_t) row * blocks * 24;
    float sums[Q5_1_BATCH_TILE];
    for (int j = 0; j < Q5_1_BATCH_TILE; ++j) {
        sums[j] = 0.0f;
    }
    dot_tile_q5_1(base, x, x_offset, cols, first, count, sums);
    for (int j = 0; j < count; ++j) {
        out[(size_t) (first + j) * rows + row] = sums[j];
    }
}

__kernel void embedding_q5_1_f32(
        __global const uchar * weights, // [vocab, blocks, 24]
        __global const int * tokens,
        __global float * out,           // [tokens, n_embd]
        const int n_embd) {
    const int t = (int) get_global_id(0);
    const int b = (int) get_global_id(1);
    const int blocks = n_embd >> 5;
    const __global uchar * blk = weights + ((size_t) tokens[t] * blocks + b) * 24;
    const float d = (float) vload_half(0, (const __global half *) blk);
    const float m = (float) vload_half(0, (const __global half *) (blk + 2));
    const uint high = (uint) blk[4] | ((uint) blk[5] << 8) |
                      ((uint) blk[6] << 16) | ((uint) blk[7] << 24);
    const __global uchar * qs = blk + 8;
    const int base = t * n_embd + b * 32;
    for (int i = 0; i < 16; ++i) {
        const int byte = qs[i];
        const int v0 = (byte & 0x0F) | (int) (((high >> i) & 1u) << 4);
        const int v1 = (byte >> 4) | (int) (((high >> (i + 16)) & 1u) << 4);
        out[base + i] = d * (float) v0 + m;
        out[base + 16 + i] = d * (float) v1 + m;
    }
}

__kernel void matvec_q4_0_f32(
        __global const uchar * weights, // [rows, blocks, 18]
        __global const float * x,       // [cols]
        __global float * out,           // [rows]
        const int cols) {
    const int row = (int) get_global_id(0);
    const int blocks = cols >> 5;
    const __global uchar * base = weights + (size_t) row * blocks * 18;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 18;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const __global uchar * qs = blk + 2;
        const int offset = b * 32;
        for (int i = 0; i < 16; ++i) {
            const int byte = qs[i];
            sum += d * (float) ((byte & 0x0F) - 8) * x[offset + i];
            sum += d * (float) ((byte >> 4) - 8) * x[offset + 16 + i];
        }
    }
    out[row] = sum;
}

__kernel void matvec_q4_0_batch(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int x_offset) {
    const int row = (int) get_global_id(0);
    const int t = (int) get_global_id(1);
    const int rows = (int) get_global_size(0);
    const int blocks = cols >> 5;
    const __global uchar * base = weights + (size_t) row * blocks * 18;
    const __global float * xrow = x + (size_t) (x_offset + t) * cols;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 18;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const __global uchar * qs = blk + 2;
        const int offset = b * 32;
        for (int i = 0; i < 16; ++i) {
            const int byte = qs[i];
            sum += d * (float) ((byte & 0x0F) - 8) * xrow[offset + i];
            sum += d * (float) ((byte >> 4) - 8) * xrow[offset + 16 + i];
        }
    }
    out[(size_t) t * rows + row] = sum;
}

#define Q4_0_BATCH_TILE 8

__kernel void matvec_q4_0_batch_t8(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int x_offset,
        const int tokens) {
    const int row = (int) get_global_id(0);
    const int tile = (int) get_global_id(1);
    const int rows = (int) get_global_size(0);
    const int first = tile * Q4_0_BATCH_TILE;
    const int count = min(Q4_0_BATCH_TILE, tokens - first);
    if (count <= 0) {
        return;
    }
    const int blocks = cols >> 5;
    const __global uchar * base = weights + (size_t) row * blocks * 18;
    float sums[Q4_0_BATCH_TILE];
    for (int j = 0; j < Q4_0_BATCH_TILE; ++j) {
        sums[j] = 0.0f;
    }
    dot_tile_q4_0(base, x, x_offset, cols, first, count, sums);
    for (int j = 0; j < count; ++j) {
        out[(size_t) (first + j) * rows + row] = sums[j];
    }
}

__kernel void embedding_q4_0_f32(
        __global const uchar * weights, // [vocab, blocks, 18]
        __global const int * tokens,
        __global float * out,           // [tokens, n_embd]
        const int n_embd) {
    const int t = (int) get_global_id(0);
    const int b = (int) get_global_id(1);
    const int blocks = n_embd >> 5;
    const __global uchar * blk = weights + ((size_t) tokens[t] * blocks + b) * 18;
    const float d = (float) vload_half(0, (const __global half *) blk);
    const __global uchar * qs = blk + 2;
    const int base = t * n_embd + b * 32;
    for (int i = 0; i < 16; ++i) {
        const int byte = qs[i];
        out[base + i] = d * (float) ((byte & 0x0F) - 8);
        out[base + 16 + i] = d * (float) ((byte >> 4) - 8);
    }
}

__kernel void matvec_q4_1_f32(
        __global const uchar * weights, // [rows, blocks, 20]
        __global const float * x,       // [cols]
        __global float * out,           // [rows]
        const int cols) {
    const int row = (int) get_global_id(0);
    const int blocks = cols >> 5;
    const __global uchar * base = weights + (size_t) row * blocks * 20;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 20;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const float m = (float) vload_half(0, (const __global half *) (blk + 2));
        const __global uchar * qs = blk + 4;
        const int offset = b * 32;
        for (int i = 0; i < 16; ++i) {
            const int byte = qs[i];
            sum += (d * (float) (byte & 0x0F) + m) * x[offset + i];
            sum += (d * (float) (byte >> 4) + m) * x[offset + 16 + i];
        }
    }
    out[row] = sum;
}

__kernel void matvec_q4_1_batch(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int x_offset) {
    const int row = (int) get_global_id(0);
    const int t = (int) get_global_id(1);
    const int rows = (int) get_global_size(0);
    const int blocks = cols >> 5;
    const __global uchar * base = weights + (size_t) row * blocks * 20;
    const __global float * xrow = x + (size_t) (x_offset + t) * cols;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 20;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const float m = (float) vload_half(0, (const __global half *) (blk + 2));
        const __global uchar * qs = blk + 4;
        const int offset = b * 32;
        for (int i = 0; i < 16; ++i) {
            const int byte = qs[i];
            sum += (d * (float) (byte & 0x0F) + m) * xrow[offset + i];
            sum += (d * (float) (byte >> 4) + m) * xrow[offset + 16 + i];
        }
    }
    out[(size_t) t * rows + row] = sum;
}

#define Q4_1_BATCH_TILE 8

__kernel void matvec_q4_1_batch_t8(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int x_offset,
        const int tokens) {
    const int row = (int) get_global_id(0);
    const int tile = (int) get_global_id(1);
    const int rows = (int) get_global_size(0);
    const int first = tile * Q4_1_BATCH_TILE;
    const int count = min(Q4_1_BATCH_TILE, tokens - first);
    if (count <= 0) {
        return;
    }
    const int blocks = cols >> 5;
    const __global uchar * base = weights + (size_t) row * blocks * 20;
    float sums[Q4_1_BATCH_TILE];
    for (int j = 0; j < Q4_1_BATCH_TILE; ++j) {
        sums[j] = 0.0f;
    }
    dot_tile_q4_1(base, x, x_offset, cols, first, count, sums);
    for (int j = 0; j < count; ++j) {
        out[(size_t) (first + j) * rows + row] = sums[j];
    }
}

__kernel void embedding_q4_1_f32(
        __global const uchar * weights, // [vocab, blocks, 20]
        __global const int * tokens,
        __global float * out,           // [tokens, n_embd]
        const int n_embd) {
    const int t = (int) get_global_id(0);
    const int b = (int) get_global_id(1);
    const int blocks = n_embd >> 5;
    const __global uchar * blk = weights + ((size_t) tokens[t] * blocks + b) * 20;
    const float d = (float) vload_half(0, (const __global half *) blk);
    const float m = (float) vload_half(0, (const __global half *) (blk + 2));
    const __global uchar * qs = blk + 4;
    const int base = t * n_embd + b * 32;
    for (int i = 0; i < 16; ++i) {
        const int byte = qs[i];
        out[base + i] = d * (float) (byte & 0x0F) + m;
        out[base + 16 + i] = d * (float) (byte >> 4) + m;
    }
}


#endif // ENABLE_FP16

__kernel void rope_f32(
        __global float * x,            // [heads, head_dim]
        __global const float * factors, // [n_rot/2]
        const int position,
        const int heads,
        const int head_dim,
        const int n_rot,
        const float freq_base) {
    const int pair = (int) get_global_id(0);
    const int head = (int) get_global_id(1);
    if (head >= heads || pair >= n_rot / 2) {
        return;
    }
    const float exponent = -2.0f * (float) pair / (float) n_rot;
    const float theta = (float) position * pow(freq_base, exponent) / factors[pair];
    const float c = cos(theta);
    const float s = sin(theta);
    const int base = head * head_dim + 2 * pair;
    const float x0 = x[base];
    const float x1 = x[base + 1];
    x[base] = x0 * c - x1 * s;
    x[base + 1] = x0 * s + x1 * c;
}


#ifdef ENABLE_FP16
// Q3_K packs the low two bits in qs, the high bit in hmask and six-bit scales
// in 12 bytes. The unpack below mirrors ggml's dequantize_row_q3_K.
static void q3k_scales(const __global uchar * raw, char * scales) {
    const uint kmask1 = 0x03030303;
    const uint kmask2 = 0x0f0f0f0f;
    uint a0 = (uint) raw[0] | ((uint) raw[1] << 8) | ((uint) raw[2] << 16) |
              ((uint) raw[3] << 24);
    uint a1 = (uint) raw[4] | ((uint) raw[5] << 8) | ((uint) raw[6] << 16) |
              ((uint) raw[7] << 24);
    uint a2 = (uint) raw[8] | ((uint) raw[9] << 8) | ((uint) raw[10] << 16) |
              ((uint) raw[11] << 24);
    const uint tmp = a2;
    const uint o2 = ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    const uint o3 = ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    const uint o0 = (a0 & kmask2) | (((tmp >> 0) & kmask1) << 4);
    const uint o1 = (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4);
    for (int i = 0; i < 4; ++i) {
        scales[i] = (char) ((o0 >> (8 * i)) & 0xFF);
        scales[4 + i] = (char) ((o1 >> (8 * i)) & 0xFF);
        scales[8 + i] = (char) ((o2 >> (8 * i)) & 0xFF);
        scales[12 + i] = (char) ((o3 >> (8 * i)) & 0xFF);
    }
}

// Extract only the two 6-bit scales needed by one lane (is, is+1). Both live
// in the same 32-bit word, so the four-group unpack is avoided per lane.
static void q3k_scale_pair(const __global uchar * raw, int is, float * s0, float * s1) {
    const uint a0 = (uint) raw[0] | ((uint) raw[1] << 8) | ((uint) raw[2] << 16) |
                    ((uint) raw[3] << 24);
    const uint a1 = (uint) raw[4] | ((uint) raw[5] << 8) | ((uint) raw[6] << 16) |
                    ((uint) raw[7] << 24);
    const uint a2 = (uint) raw[8] | ((uint) raw[9] << 8) | ((uint) raw[10] << 16) |
                    ((uint) raw[11] << 24);
    const uint kmask1 = 0x03030303;
    const uint kmask2 = 0x0f0f0f0f;
    const int group = is >> 2;
    uint o;
    if (group == 0) {
        o = (a0 & kmask2) | (((a2 >> 0) & kmask1) << 4);
    } else if (group == 1) {
        o = (a1 & kmask2) | (((a2 >> 2) & kmask1) << 4);
    } else if (group == 2) {
        o = ((a0 >> 4) & kmask2) | (((a2 >> 4) & kmask1) << 4);
    } else {
        o = ((a1 >> 4) & kmask2) | (((a2 >> 6) & kmask1) << 4);
    }
    const int shift = (is & 3) * 8;
    *s0 = (float) ((char) ((o >> shift) & 0xFF) - 32);
    *s1 = (float) ((char) ((o >> (shift + 8)) & 0xFF) - 32);
}

static int4 q3k_u8x4(const __global uchar * p) {
    return (int4) (p[0], p[1], p[2], p[3]);
}

__kernel void embedding_q3k_f32(
        __global const uchar * weights, // [vocab, blocks, 110]
        __global const int * tokens,
        __global float * out,           // [tokens, n_embd]
        const int n_embd) {
    const int t = (int) get_global_id(0);
    const int b = (int) get_global_id(1);
    const int blocks = n_embd >> 8;
    const __global uchar * blk = weights + ((size_t) tokens[t] * blocks + b) * 110;
    char scales[16];
    q3k_scales(blk + 96, scales);
    const float d = (float) vload_half(0, (const __global half *) (blk + 108));
    const __global uchar * q = blk + 32;
    const int base = t * n_embd + b * 256;
    int position = 0;
    uint m = 1;
    int is = 0;
    for (int hb = 0; hb < 2; ++hb) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            const float dl0 = d * (float) (scales[is++] - 32);
            for (int l = 0; l < 16; ++l) {
                const int value = (int) ((q[l] >> shift) & 3) - ((blk[l] & m) ? 0 : 4);
                out[base + position++] = dl0 * (float) value;
            }
            const float dl1 = d * (float) (scales[is++] - 32);
            for (int l = 0; l < 16; ++l) {
                const int value = (int) ((q[l + 16] >> shift) & 3) -
                                  ((blk[l + 16] & m) ? 0 : 4);
                out[base + position++] = dl1 * (float) value;
            }
            shift += 2;
            m <<= 1;
        }
        q += 32;
    }
}

__kernel void matvec_q3k_decode_vec(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols) {
    const int row = (int) get_global_id(0);
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) row * blocks * 110;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 110;
        char scales[16];
        q3k_scales(blk + 96, scales);
        const float d = (float) vload_half(0, (const __global half *) (blk + 108));
        const __global uchar * q = blk + 32;
        int position = b * 256;
        uint m = 1;
        int is = 0;
        for (int hb = 0; hb < 2; ++hb) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                const float dl0 = d * (float) (scales[is++] - 32);
                for (int chunk = 0; chunk < 4; ++chunk) {
                    const int4 qv = q3k_u8x4(q + chunk * 4);
                    const int4 hv = q3k_u8x4(blk + chunk * 4);
                    const int4 present = (hv & (int4) (m)) != 0;
                    const int4 low = (qv >> (int4) (shift)) & (int4) (3);
                    const int4 value = low - ((~present) & (int4) (4));
                    sum += dot(convert_float4(value) * dl0,
                               vload4(0, x + position + chunk * 4));
                }
                position += 16;
                const float dl1 = d * (float) (scales[is++] - 32);
                for (int chunk = 0; chunk < 4; ++chunk) {
                    const int4 qv = q3k_u8x4(q + 16 + chunk * 4);
                    const int4 hv = q3k_u8x4(blk + 16 + chunk * 4);
                    const int4 present = (hv & (int4) (m)) != 0;
                    const int4 low = (qv >> (int4) (shift)) & (int4) (3);
                    const int4 value = low - ((~present) & (int4) (4));
                    sum += dot(convert_float4(value) * dl1,
                               vload4(0, x + position + chunk * 4));
                }
                position += 16;
                shift += 2;
                m <<= 1;
            }
            q += 32;
        }
    }
    out[row] = sum;
}

__kernel void matvec_q3k_batch_t8_vec(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int x_offset,
        const int tokens) {
    const int row = (int) get_global_id(0);
    const int rows = (int) get_global_size(0);
    const int base_token = (int) get_global_id(1) * 8;
    const int count = min(8, tokens - base_token);
    if (count <= 0) return;
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) row * blocks * 110;
    const __global float * xs[8];
    for (int u = 0; u < count; ++u) {
        xs[u] = x + (size_t) (x_offset + base_token + u) * cols;
    }
    float sums[8];
    for (int u = 0; u < 8; ++u) sums[u] = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 110;
        char scales[16];
        q3k_scales(blk + 96, scales);
        const float d = (float) vload_half(0, (const __global half *) (blk + 108));
        const __global uchar * q = blk + 32;
        int position = b * 256;
        uint m = 1;
        int is = 0;
        for (int hb = 0; hb < 2; ++hb) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                const float dl0 = d * (float) (scales[is++] - 32);
                for (int chunk = 0; chunk < 4; ++chunk) {
                    const int4 qv = q3k_u8x4(q + chunk * 4);
                    const int4 hv = q3k_u8x4(blk + chunk * 4);
                    const int4 present = (hv & (int4) (m)) != 0;
                    const int4 low = (qv >> (int4) (shift)) & (int4) (3);
                    const int4 value = low - ((~present) & (int4) (4));
                    const float4 qf = convert_float4(value) * dl0;
                    for (int u = 0; u < count; ++u) {
                        sums[u] += dot(qf, vload4(0, xs[u] + position + chunk * 4));
                    }
                }
                position += 16;
                const float dl1 = d * (float) (scales[is++] - 32);
                for (int chunk = 0; chunk < 4; ++chunk) {
                    const int4 qv = q3k_u8x4(q + 16 + chunk * 4);
                    const int4 hv = q3k_u8x4(blk + 16 + chunk * 4);
                    const int4 present = (hv & (int4) (m)) != 0;
                    const int4 low = (qv >> (int4) (shift)) & (int4) (3);
                    const int4 value = low - ((~present) & (int4) (4));
                    const float4 qf = convert_float4(value) * dl1;
                    for (int u = 0; u < count; ++u) {
                        sums[u] += dot(qf, vload4(0, xs[u] + position + chunk * 4));
                    }
                }
                position += 16;
                shift += 2;
                m <<= 1;
            }
            q += 32;
        }
    }
    for (int u = 0; u < count; ++u) {
        out[(size_t) (base_token + u) * rows + row] = sums[u];
    }
}

// Q3_K expert variants: one row per work-item, like the dense Q3_K decode
// kernel. Q3_K is the type that lets an 8x7B Mixtral fit in 22 GB.
__kernel void matvec_q3k_expert_batch(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        __global const int * expert_ids,
        const int expert_stride,
        const int x_stride) {
    const int row = (int) get_global_id(0);
    const int slot = (int) get_global_id(1);
    const int rows = (int) get_global_size(0);
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) expert_ids[slot] * expert_stride +
                                  (size_t) row * blocks * 110;
    const __global float * xb = x + (size_t) slot * x_stride;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 110;
        char scales[16];
        q3k_scales(blk + 96, scales);
        const float d = (float) vload_half(0, (const __global half *) (blk + 108));
        const __global uchar * q = blk + 32;
        int position = b * 256;
        uint m = 1;
        int is = 0;
        for (int hb = 0; hb < 2; ++hb) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                const float dl0 = d * (float) (scales[is++] - 32);
                for (int chunk = 0; chunk < 4; ++chunk) {
                    const int4 qv = q3k_u8x4(q + chunk * 4);
                    const int4 hv = q3k_u8x4(blk + chunk * 4);
                    const int4 present = (hv & (int4) (m)) != 0;
                    const int4 low = (qv >> (int4) (shift)) & (int4) (3);
                    const int4 value = low - ((~present) & (int4) (4));
                    sum += dot(convert_float4(value) * dl0,
                               vload4(0, xb + position + chunk * 4));
                }
                position += 16;
                const float dl1 = d * (float) (scales[is++] - 32);
                for (int chunk = 0; chunk < 4; ++chunk) {
                    const int4 qv = q3k_u8x4(q + 16 + chunk * 4);
                    const int4 hv = q3k_u8x4(blk + 16 + chunk * 4);
                    const int4 present = (hv & (int4) (m)) != 0;
                    const int4 low = (qv >> (int4) (shift)) & (int4) (3);
                    const int4 value = low - ((~present) & (int4) (4));
                    sum += dot(convert_float4(value) * dl1,
                               vload4(0, xb + position + chunk * 4));
                }
                position += 16;
                shift += 2;
                m <<= 1;
            }
            q += 32;
        }
    }
    out[(size_t) slot * rows + row] = sum;
}

__kernel void matvec_q3k_expert_tokens_t4(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int expert_offset,
        __global const int * token_ids,
        const int x_stride,
        const int x_by_token,
        const int tokens) {
    const int row = (int) get_global_id(0);
    const int rows = (int) get_global_size(0);
    const int base_slot = (int) get_global_id(1) * 4;
    const int count = min(4, tokens - base_slot);
    if (count <= 0) return;
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) expert_offset + (size_t) row * blocks * 110;
    const __global float * xs[4];
    for (int t = 0; t < 4; ++t) {
        const int slot = min(base_slot + t, tokens - 1);
        xs[t] = x + (size_t) (x_by_token ? token_ids[slot] : slot) * x_stride;
    }
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 110;
        char scales[16];
        q3k_scales(blk + 96, scales);
        const float d = (float) vload_half(0, (const __global half *) (blk + 108));
        const __global uchar * q = blk + 32;
        int position = b * 256;
        uint m = 1;
        int is = 0;
        for (int hb = 0; hb < 2; ++hb) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                const float dl0 = d * (float) (scales[is++] - 32);
                for (int chunk = 0; chunk < 4; ++chunk) {
                    const int4 qv = q3k_u8x4(q + chunk * 4);
                    const int4 hv = q3k_u8x4(blk + chunk * 4);
                    const int4 present = (hv & (int4) (m)) != 0;
                    const int4 low = (qv >> (int4) (shift)) & (int4) (3);
                    const int4 value = low - ((~present) & (int4) (4));
                    const float4 qf = convert_float4(value) * dl0;
                    for (int t = 0; t < count; ++t) {
                        sums[t] += dot(qf, vload4(0, xs[t] + position + chunk * 4));
                    }
                }
                position += 16;
                const float dl1 = d * (float) (scales[is++] - 32);
                for (int chunk = 0; chunk < 4; ++chunk) {
                    const int4 qv = q3k_u8x4(q + 16 + chunk * 4);
                    const int4 hv = q3k_u8x4(blk + 16 + chunk * 4);
                    const int4 present = (hv & (int4) (m)) != 0;
                    const int4 low = (qv >> (int4) (shift)) & (int4) (3);
                    const int4 value = low - ((~present) & (int4) (4));
                    const float4 qf = convert_float4(value) * dl1;
                    for (int t = 0; t < count; ++t) {
                        sums[t] += dot(qf, vload4(0, xs[t] + position + chunk * 4));
                    }
                }
                position += 16;
                shift += 2;
                m <<= 1;
            }
            q += 32;
        }
    }
    for (int t = 0; t < count; ++t) {
        out[(size_t) (base_slot + t) * rows + row] = sums[t];
    }
}

__kernel void embedding_q2k_f32(
        __global const uchar * weights, // [vocab, blocks, 84]
        __global const int * tokens,
        __global float * out,           // [tokens, n_embd]
        const int n_embd) {
    const int t = (int) get_global_id(0);
    const int b = (int) get_global_id(1);
    const int blocks = n_embd >> 8;
    const __global uchar * blk = weights + ((size_t) tokens[t] * blocks + b) * 84;
    const float d = (float) vload_half(0, (const __global half *) (blk + 80));
    const float dmin = (float) vload_half(0, (const __global half *) (blk + 82));
    const __global uchar * q = blk + 16;
    const int base = t * n_embd + b * 256;
    int position = 0;
    int is = 0;
    for (int n = 0; n < 2; ++n) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            uchar sc = blk[is++];
            const float dl = d * (float) (sc & 0x0F);
            const float ml = dmin * (float) (sc >> 4);
            for (int l = 0; l < 16; ++l) {
                out[base + position++] = dl * (float) ((q[l] >> shift) & 3) - ml;
            }
            sc = blk[is++];
            const float dl1 = d * (float) (sc & 0x0F);
            const float ml1 = dmin * (float) (sc >> 4);
            for (int l = 0; l < 16; ++l) {
                out[base + position++] = dl1 * (float) ((q[l + 16] >> shift) & 3) - ml1;
            }
            shift += 2;
        }
        q += 32;
    }
}

__kernel void matvec_q2k_decode_vec(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols) {
    const int row = (int) get_global_id(0);
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) row * blocks * 84;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 84;
        const float d = (float) vload_half(0, (const __global half *) (blk + 80));
        const float dmin = (float) vload_half(0, (const __global half *) (blk + 82));
        const __global uchar * q = blk + 16;
        int position = b * 256;
        int is = 0;
        for (int n = 0; n < 2; ++n) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uchar sc = blk[is++];
                const float dl = d * (float) (sc & 0x0F);
                const float ml = dmin * (float) (sc >> 4);
                for (int l = 0; l < 16; ++l) {
                    sum += (dl * (float) ((q[l] >> shift) & 3) - ml) * x[position + l];
                }
                position += 16;
                sc = blk[is++];
                const float dl1 = d * (float) (sc & 0x0F);
                const float ml1 = dmin * (float) (sc >> 4);
                for (int l = 0; l < 16; ++l) {
                    sum += (dl1 * (float) ((q[l + 16] >> shift) & 3) - ml1) *
                           x[position + l];
                }
                position += 16;
                shift += 2;
            }
            q += 32;
        }
    }
    out[row] = sum;
}

__kernel void matvec_q2k_batch_t8_vec(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int x_offset,
        const int tokens) {
    const int row = (int) get_global_id(0);
    const int rows = (int) get_global_size(0);
    const int base_token = (int) get_global_id(1) * 8;
    const int count = min(8, tokens - base_token);
    if (count <= 0) return;
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) row * blocks * 84;
    const __global float * xs[8];
    for (int u = 0; u < count; ++u) {
        xs[u] = x + (size_t) (x_offset + base_token + u) * cols;
    }
    float sums[8];
    for (int u = 0; u < 8; ++u) sums[u] = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 84;
        const float d = (float) vload_half(0, (const __global half *) (blk + 80));
        const float dmin = (float) vload_half(0, (const __global half *) (blk + 82));
        const __global uchar * q = blk + 16;
        int position = b * 256;
        int is = 0;
        for (int n = 0; n < 2; ++n) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uchar sc = blk[is++];
                const float dl = d * (float) (sc & 0x0F);
                const float ml = dmin * (float) (sc >> 4);
                for (int l = 0; l < 16; ++l) {
                    const float value = dl * (float) ((q[l] >> shift) & 3) - ml;
                    for (int u = 0; u < count; ++u) {
                        sums[u] += value * xs[u][position + l];
                    }
                }
                position += 16;
                sc = blk[is++];
                const float dl1 = d * (float) (sc & 0x0F);
                const float ml1 = dmin * (float) (sc >> 4);
                for (int l = 0; l < 16; ++l) {
                    const float value = dl1 * (float) ((q[l + 16] >> shift) & 3) - ml1;
                    for (int u = 0; u < count; ++u) {
                        sums[u] += value * xs[u][position + l];
                    }
                }
                position += 16;
                shift += 2;
            }
            q += 32;
        }
    }
    for (int u = 0; u < count; ++u) {
        out[(size_t) (base_token + u) * rows + row] = sums[u];
    }
}

#ifdef cl_khr_subgroups
// Eight lanes per row; lane l owns the 32-value Q3_K group (hb, j) = (l/4,
// l%4). The block is decoded once and reduced across the sub-group.
SG8
__kernel void matvec_q3k_expert_batch_sg8(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        __global const int * expert_ids,
        const int expert_stride,
        const int x_stride) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    const int lane = gid & 7;
    const int slot = (int) get_global_id(1);
    const int rows = (int) get_global_size(0) >> 3;
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) expert_ids[slot] * expert_stride +
                                  (size_t) row * blocks * 110;
    const __global float * xb = x + (size_t) slot * x_stride;
    const int hb = lane >> 2;
    const int j = lane & 3;
    const int shift = j * 2;
    const uint m = 1u << lane;
    const int is = hb * 8 + j * 2;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 110;
        char scales[16];
        q3k_scales(blk + 96, scales);
        const float d = (float) vload_half(0, (const __global half *) (blk + 108));
        const __global uchar * q = blk + 32 + hb * 32;
        const float dl0 = d * (float) (scales[is] - 32);
        const float dl1 = d * (float) (scales[is + 1] - 32);
        int position = b * 256 + hb * 128 + j * 32;
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int4 qv = q3k_u8x4(q + chunk * 4);
            const int4 hv = q3k_u8x4(blk + chunk * 4);
            const int4 present = (hv & (int4) (m)) != 0;
            const int4 low = (qv >> (int4) (shift)) & (int4) (3);
            const int4 value = low - ((~present) & (int4) (4));
            sum += dot(convert_float4(value) * dl0,
                       vload4(0, xb + position + chunk * 4));
        }
        position += 16;
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int4 qv = q3k_u8x4(q + 16 + chunk * 4);
            const int4 hv = q3k_u8x4(blk + 16 + chunk * 4);
            const int4 present = (hv & (int4) (m)) != 0;
            const int4 low = (qv >> (int4) (shift)) & (int4) (3);
            const int4 value = low - ((~present) & (int4) (4));
            sum += dot(convert_float4(value) * dl1,
                       vload4(0, xb + position + chunk * 4));
        }
    }
    const float total = sub_group_reduce_add(sum);
    if (lane == 0) {
        out[(size_t) slot * rows + row] = total;
    }
}

SG8
__kernel void matvec_q3k_expert_tokens_t4_sg8(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int expert_offset,
        __global const int * token_ids,
        const int x_stride,
        const int x_by_token,
        const int tokens) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    const int lane = gid & 7;
    const int rows = (int) get_global_size(0) >> 3;
    const int base_slot = (int) get_global_id(1) * 4;
    const int count = min(4, tokens - base_slot);
    if (count <= 0) return;
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) expert_offset + (size_t) row * blocks * 110;
    const __global float * xs[4];
    for (int t = 0; t < 4; ++t) {
        const int slot = min(base_slot + t, tokens - 1);
        xs[t] = x + (size_t) (x_by_token ? token_ids[slot] : slot) * x_stride;
    }
    const int hb = lane >> 2;
    const int j = lane & 3;
    const int shift = j * 2;
    const uint m = 1u << lane;
    const int is = hb * 8 + j * 2;
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 110;
        char scales[16];
        q3k_scales(blk + 96, scales);
        const float d = (float) vload_half(0, (const __global half *) (blk + 108));
        const __global uchar * q = blk + 32 + hb * 32;
        const float dl0 = d * (float) (scales[is] - 32);
        const float dl1 = d * (float) (scales[is + 1] - 32);
        int position = b * 256 + hb * 128 + j * 32;
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int4 qv = q3k_u8x4(q + chunk * 4);
            const int4 hv = q3k_u8x4(blk + chunk * 4);
            const int4 present = (hv & (int4) (m)) != 0;
            const int4 low = (qv >> (int4) (shift)) & (int4) (3);
            const int4 value = low - ((~present) & (int4) (4));
            const float4 qf = convert_float4(value) * dl0;
            for (int t = 0; t < count; ++t) {
                sums[t] += dot(qf, vload4(0, xs[t] + position + chunk * 4));
            }
        }
        position += 16;
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int4 qv = q3k_u8x4(q + 16 + chunk * 4);
            const int4 hv = q3k_u8x4(blk + 16 + chunk * 4);
            const int4 present = (hv & (int4) (m)) != 0;
            const int4 low = (qv >> (int4) (shift)) & (int4) (3);
            const int4 value = low - ((~present) & (int4) (4));
            const float4 qf = convert_float4(value) * dl1;
            for (int t = 0; t < count; ++t) {
                sums[t] += dot(qf, vload4(0, xs[t] + position + chunk * 4));
            }
        }
    }
    for (int t = 0; t < count; ++t) {
        const float total = sub_group_reduce_add(sums[t]);
        if (lane == 0) {
            out[(size_t) (base_slot + t) * rows + row] = total;
        }
    }
}

SG8
__kernel void matvec_q3k_expert_batch_sg8_shared(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        __global const int * expert_ids,
        const int expert_stride,
        const int x_stride) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    const int lane = gid & 7;
    const int slot = (int) get_global_id(1);
    const int rows = (int) get_global_size(0) >> 3;
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) expert_ids[slot] * expert_stride +
                                  (size_t) row * blocks * 110;
    const __global float * xb = x + (size_t) slot * x_stride;
    const int hb = lane >> 2;
    const int j = lane & 3;
    const int shift = j * 2;
    const uint m = 1u << lane;
    const int is = hb * 8 + j * 2;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 110;
        float s0 = 0.0f, s1 = 0.0f;
        q3k_scale_pair(blk + 96, is, &s0, &s1);
        const float d = (float) vload_half(0, (const __global half *) (blk + 108));
        const __global uchar * q = blk + 32 + hb * 32;
        const float dl0 = d * s0;
        const float dl1 = d * s1;
        int position = b * 256 + hb * 128 + j * 32;
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int4 qv = q3k_u8x4(q + chunk * 4);
            const int4 hv = q3k_u8x4(blk + chunk * 4);
            const int4 present = (hv & (int4) (m)) != 0;
            const int4 low = (qv >> (int4) (shift)) & (int4) (3);
            const int4 value = low - ((~present) & (int4) (4));
            const float4 qf = convert_float4(value) * dl0;
            sum += dot(qf, vload4(0, xb + position + chunk * 4));
        }
        position += 16;
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int4 qv = q3k_u8x4(q + 16 + chunk * 4);
            const int4 hv = q3k_u8x4(blk + 16 + chunk * 4);
            const int4 present = (hv & (int4) (m)) != 0;
            const int4 low = (qv >> (int4) (shift)) & (int4) (3);
            const int4 value = low - ((~present) & (int4) (4));
            const float4 qf = convert_float4(value) * dl1;
            sum += dot(qf, vload4(0, xb + position + chunk * 4));
        }
    }
    const float total = sub_group_reduce_add(sum);
    if (lane == 0) {
        out[(size_t) slot * rows + row] = total;
    }
}

SG8
__kernel void matvec_q3k_expert_tokens_t4_sg8_shared(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int expert_offset,
        __global const int * token_ids,
        const int x_stride,
        const int x_by_token,
        const int tokens) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    const int lane = gid & 7;
    const int rows = (int) get_global_size(0) >> 3;
    const int base_slot = (int) get_global_id(1) * 4;
    const int count = min(4, tokens - base_slot);
    if (count <= 0) return;
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) expert_offset + (size_t) row * blocks * 110;
    const __global float * xs[4];
    for (int t = 0; t < 4; ++t) {
        const int slot = min(base_slot + t, tokens - 1);
        xs[t] = x + (size_t) (x_by_token ? token_ids[slot] : slot) * x_stride;
    }
    const int hb = lane >> 2;
    const int j = lane & 3;
    const int shift = j * 2;
    const uint m = 1u << lane;
    const int is = hb * 8 + j * 2;
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 110;
        float s0 = 0.0f, s1 = 0.0f;
        q3k_scale_pair(blk + 96, is, &s0, &s1);
        const float d = (float) vload_half(0, (const __global half *) (blk + 108));
        const __global uchar * q = blk + 32 + hb * 32;
        const float dl0 = d * s0;
        const float dl1 = d * s1;
        int position = b * 256 + hb * 128 + j * 32;
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int4 qv = q3k_u8x4(q + chunk * 4);
            const int4 hv = q3k_u8x4(blk + chunk * 4);
            const int4 present = (hv & (int4) (m)) != 0;
            const int4 low = (qv >> (int4) (shift)) & (int4) (3);
            const int4 value = low - ((~present) & (int4) (4));
            const float4 qf = convert_float4(value) * dl0;
            for (int t = 0; t < count; ++t) {
                sums[t] += dot(qf, vload4(0, xs[t] + position + chunk * 4));
            }
        }
        position += 16;
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int4 qv = q3k_u8x4(q + 16 + chunk * 4);
            const int4 hv = q3k_u8x4(blk + 16 + chunk * 4);
            const int4 present = (hv & (int4) (m)) != 0;
            const int4 low = (qv >> (int4) (shift)) & (int4) (3);
            const int4 value = low - ((~present) & (int4) (4));
            const float4 qf = convert_float4(value) * dl1;
            for (int t = 0; t < count; ++t) {
                sums[t] += dot(qf, vload4(0, xs[t] + position + chunk * 4));
            }
        }
    }
    for (int t = 0; t < count; ++t) {
        const float total = sub_group_reduce_add(sums[t]);
        if (lane == 0) {
            out[(size_t) (base_slot + t) * rows + row] = total;
        }
    }
}

SG8
__kernel void matvec_q2k_decode_sg8(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    const int lane = gid & 7;
    const int rows = (int) get_global_size(0) >> 3;
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) row * blocks * 84;
    const int hb = lane >> 2;
    const int j = lane & 3;
    const int shift = j * 2;
    const int is = hb * 8 + j * 2;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 84;
        const float d = (float) vload_half(0, (const __global half *) (blk + 80));
        const float dmin = (float) vload_half(0, (const __global half *) (blk + 82));
        const __global uchar * q = blk + 16 + hb * 32;
        const uchar sc0 = blk[is];
        const uchar sc1 = blk[is + 1];
        const float dl0 = d * (float) (sc0 & 0x0F);
        const float ml0 = dmin * (float) (sc0 >> 4);
        const float dl1 = d * (float) (sc1 & 0x0F);
        const float ml1 = dmin * (float) (sc1 >> 4);
        int position = b * 256 + hb * 128 + j * 32;
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int4 qv = q3k_u8x4(q + chunk * 4);
            const int4 values = (qv >> (int4) (shift)) & (int4) (3);
            const float4 qf = convert_float4(values) * dl0 - (float4) (ml0);
            sum += dot(qf, vload4(0, x + position + chunk * 4));
        }
        position += 16;
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int4 qv = q3k_u8x4(q + 16 + chunk * 4);
            const int4 values = (qv >> (int4) (shift)) & (int4) (3);
            const float4 qf = convert_float4(values) * dl1 - (float4) (ml1);
            sum += dot(qf, vload4(0, x + position + chunk * 4));
        }
    }
    const float total = sub_group_reduce_add(sum);
    if (lane == 0) {
        out[row] = total;
    }
}

SG8
__kernel void matvec_q2k_batch_t4_sg8(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int x_offset,
        const int tokens) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    const int lane = gid & 7;
    const int rows = (int) get_global_size(0) >> 3;
    const int base_slot = (int) get_global_id(1) * 4;
    const int count = min(4, tokens - base_slot);
    if (count <= 0) return;
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) row * blocks * 84;
    const __global float * xs[4];
    for (int t = 0; t < 4; ++t) {
        xs[t] = x + (size_t) (x_offset + base_slot + t) * cols;
    }
    const int hb = lane >> 2;
    const int j = lane & 3;
    const int shift = j * 2;
    const int is = hb * 8 + j * 2;
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 84;
        const float d = (float) vload_half(0, (const __global half *) (blk + 80));
        const float dmin = (float) vload_half(0, (const __global half *) (blk + 82));
        const __global uchar * q = blk + 16 + hb * 32;
        const uchar sc0 = blk[is];
        const uchar sc1 = blk[is + 1];
        const float dl0 = d * (float) (sc0 & 0x0F);
        const float ml0 = dmin * (float) (sc0 >> 4);
        const float dl1 = d * (float) (sc1 & 0x0F);
        const float ml1 = dmin * (float) (sc1 >> 4);
        int position = b * 256 + hb * 128 + j * 32;
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int4 qv = q3k_u8x4(q + chunk * 4);
            const int4 values = (qv >> (int4) (shift)) & (int4) (3);
            const float4 qf = convert_float4(values) * dl0 - (float4) (ml0);
            for (int t = 0; t < count; ++t) {
                sums[t] += dot(qf, vload4(0, xs[t] + position + chunk * 4));
            }
        }
        position += 16;
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int4 qv = q3k_u8x4(q + 16 + chunk * 4);
            const int4 values = (qv >> (int4) (shift)) & (int4) (3);
            const float4 qf = convert_float4(values) * dl1 - (float4) (ml1);
            for (int t = 0; t < count; ++t) {
                sums[t] += dot(qf, vload4(0, xs[t] + position + chunk * 4));
            }
        }
    }
    for (int t = 0; t < count; ++t) {
        const float total = sub_group_reduce_add(sums[t]);
        if (lane == 0) {
            out[(size_t) (base_slot + t) * rows + row] = total;
        }
    }
}

SG8
__kernel void matvec_q2k_expert_batch_sg8(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        __global const int * expert_ids,
        const int expert_stride,
        const int x_stride) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    const int lane = gid & 7;
    const int slot = (int) get_global_id(1);
    const int rows = (int) get_global_size(0) >> 3;
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) expert_ids[slot] * expert_stride +
                                  (size_t) row * blocks * 84;
    const __global float * xb = x + (size_t) slot * x_stride;
    const int hb = lane >> 2;
    const int j = lane & 3;
    const int shift = j * 2;
    const int is = hb * 8 + j * 2;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 84;
        const float d = (float) vload_half(0, (const __global half *) (blk + 80));
        const float dmin = (float) vload_half(0, (const __global half *) (blk + 82));
        const __global uchar * q = blk + 16 + hb * 32;
        const uchar sc0 = blk[is];
        const uchar sc1 = blk[is + 1];
        const float dl0 = d * (float) (sc0 & 0x0F);
        const float ml0 = dmin * (float) (sc0 >> 4);
        const float dl1 = d * (float) (sc1 & 0x0F);
        const float ml1 = dmin * (float) (sc1 >> 4);
        int position = b * 256 + hb * 128 + j * 32;
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int4 qv = q3k_u8x4(q + chunk * 4);
            const int4 values = (qv >> (int4) (shift)) & (int4) (3);
            const float4 qf = convert_float4(values) * dl0 - (float4) (ml0);
            sum += dot(qf, vload4(0, xb + position + chunk * 4));
        }
        position += 16;
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int4 qv = q3k_u8x4(q + 16 + chunk * 4);
            const int4 values = (qv >> (int4) (shift)) & (int4) (3);
            const float4 qf = convert_float4(values) * dl1 - (float4) (ml1);
            sum += dot(qf, vload4(0, xb + position + chunk * 4));
        }
    }
    const float total = sub_group_reduce_add(sum);
    if (lane == 0) {
        out[(size_t) slot * rows + row] = total;
    }
}

SG8
__kernel void matvec_q2k_expert_tokens_t4_sg8(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int expert_offset,
        __global const int * token_ids,
        const int x_stride,
        const int x_by_token,
        const int tokens) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    const int lane = gid & 7;
    const int rows = (int) get_global_size(0) >> 3;
    const int base_slot = (int) get_global_id(1) * 4;
    const int count = min(4, tokens - base_slot);
    if (count <= 0) return;
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) expert_offset + (size_t) row * blocks * 84;
    const __global float * xs[4];
    for (int t = 0; t < 4; ++t) {
        const int slot = min(base_slot + t, tokens - 1);
        xs[t] = x + (size_t) (x_by_token ? token_ids[slot] : slot) * x_stride;
    }
    const int hb = lane >> 2;
    const int j = lane & 3;
    const int shift = j * 2;
    const int is = hb * 8 + j * 2;
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 84;
        const float d = (float) vload_half(0, (const __global half *) (blk + 80));
        const float dmin = (float) vload_half(0, (const __global half *) (blk + 82));
        const __global uchar * q = blk + 16 + hb * 32;
        const uchar sc0 = blk[is];
        const uchar sc1 = blk[is + 1];
        const float dl0 = d * (float) (sc0 & 0x0F);
        const float ml0 = dmin * (float) (sc0 >> 4);
        const float dl1 = d * (float) (sc1 & 0x0F);
        const float ml1 = dmin * (float) (sc1 >> 4);
        int position = b * 256 + hb * 128 + j * 32;
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int4 qv = q3k_u8x4(q + chunk * 4);
            const int4 values = (qv >> (int4) (shift)) & (int4) (3);
            const float4 qf = convert_float4(values) * dl0 - (float4) (ml0);
            for (int t = 0; t < count; ++t) {
                sums[t] += dot(qf, vload4(0, xs[t] + position + chunk * 4));
            }
        }
        position += 16;
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int4 qv = q3k_u8x4(q + 16 + chunk * 4);
            const int4 values = (qv >> (int4) (shift)) & (int4) (3);
            const float4 qf = convert_float4(values) * dl1 - (float4) (ml1);
            for (int t = 0; t < count; ++t) {
                sums[t] += dot(qf, vload4(0, xs[t] + position + chunk * 4));
            }
        }
    }
    for (int t = 0; t < count; ++t) {
        const float total = sub_group_reduce_add(sums[t]);
        if (lane == 0) {
            out[(size_t) (base_slot + t) * rows + row] = total;
        }
    }
}
#endif

// Mirrored by smollm3_layout.hpp. A packed tile stores 32 aligned bit
// planes followed by the 32 original 18-byte scale records.
typedef struct {
    __global const uchar * bits;
    __global const char * scales;
    float d;
} dense_q6;

static dense_q6 dense_q6_at(__global const uchar * weights, size_t i, int packed) {
    const size_t tile = (i >> 5) * (32 * 210);
    const int slot = i & 31;
    const __global uchar * bits = weights + (packed ? tile + slot * 192 : i * 210);
    const __global uchar * meta = packed ? weights + tile + 32 * 192 + slot * 18 : bits + 192;
    dense_q6 block = {bits, (const __global char *)meta,
                      vload_half(0, (const __global half *)(meta + 16))};
    return block;
}

__kernel void embedding_q6k_f32(
        __global const uchar * weights, // [vocab, blocks, 210]
        __global const int * tokens,
        __global float * out,           // [tokens, n_embd]
        const int n_embd, const int packed) {
    const int t = (int) get_global_id(0);
    const int b = (int) get_global_id(1);
    const int blocks = n_embd >> 8;
    const dense_q6 block = dense_q6_at(weights, (size_t)tokens[t] * blocks + b, packed);
    const __global uchar * ql = block.bits;
    const __global uchar * qh = ql + 128;
    const __global char * scales = block.scales;
    const float d = block.d;
    const int base = t * n_embd + b * 256;
    for (int e = 0; e < 256; ++e) {
        const int s = e >> 5;
        const int within = e & 31;
        const int group = e >> 4;
        const int ql_index = (s >> 2) * 64 + (s & 1) * 32 + within;
        const int ql_value = (s & 2) ? ((ql[ql_index] >> 4) & 0x0F) : (ql[ql_index] & 0x0F);
        const int qh_index = (s >> 2) * 32 + within;
        const int qh_value = (qh[qh_index] >> ((s & 3) * 2)) & 0x03;
        const int value = (ql_value | (qh_value << 4)) - 32;
        out[base + e] = d * (float) scales[group] * (float) value;
    }
}

__kernel void embedding_q4k_f32(
        __global const uchar * weights, // [vocab, blocks, 144]
        __global const int * tokens,
        __global float * out,           // [tokens, n_embd]
        const int n_embd) {
    const int t = (int) get_global_id(0);
    const int b = (int) get_global_id(1);
    const int blocks = n_embd >> 8;
    const __global uchar * blk = weights + ((size_t) tokens[t] * blocks + b) * 144;
    const float d = (float) vload_half(0, (const __global half *) blk);
    const float dmin = (float) vload_half(0, (const __global half *) (blk + 2));
    int sc[8];
    int mn[8];
    for (int j = 0; j < 4; ++j) {
        sc[j]     = (int) (blk[4 + j] & 0x3F);
        mn[j]     = (int) (blk[8 + j] & 0x3F);
        sc[j + 4] = (int) ((blk[12 + j] & 0x0F) | ((blk[4 + j] >> 2) & 0x30));
        mn[j + 4] = (int) ((blk[12 + j] >> 4)       | ((blk[8 + j] >> 2) & 0x30));
    }
    const __global uchar * qs = blk + 16;
    const int base = t * n_embd + b * 256;
    for (int j = 0; j < 8; ++j) {
        const float scale = d * (float) sc[j];
        const float minv = dmin * (float) mn[j];
        const __global uchar * q = qs + (j >> 1) * 32;
        for (int i = 0; i < 32; ++i) {
            const int value = (j & 1) ? (q[i] >> 4) : (q[i] & 0x0F);
            out[base + j * 32 + i] = scale * (float) value - minv;
        }
    }
}

__kernel void embedding_q5k_f32(
        __global const uchar * weights, // [vocab, blocks, 176]
        __global const int * tokens,
        __global float * out,           // [tokens, n_embd]
        const int n_embd) {
    const int t = (int) get_global_id(0);
    const int b = (int) get_global_id(1);
    const int blocks = n_embd >> 8;
    const __global uchar * blk = weights + ((size_t) tokens[t] * blocks + b) * 176;
    const float d = (float) vload_half(0, (const __global half *) blk);
    const float dmin = (float) vload_half(0, (const __global half *) (blk + 2));
    int sc[8];
    int mn[8];
    for (int j = 0; j < 4; ++j) {
        sc[j]     = (int) (blk[4 + j] & 0x3F);
        mn[j]     = (int) (blk[8 + j] & 0x3F);
        sc[j + 4] = (int) ((blk[12 + j] & 0x0F) | ((blk[4 + j] >> 2) & 0x30));
        mn[j + 4] = (int) ((blk[12 + j] >> 4)       | ((blk[8 + j] >> 2) & 0x30));
    }
    const __global uchar * qh = blk + 16;
    const __global uchar * qs = blk + 48;
    const int base = t * n_embd + b * 256;
    for (int j = 0; j < 8; ++j) {
        const float scale = d * (float) sc[j];
        const float minv = dmin * (float) mn[j];
        const __global uchar * q = qs + (j >> 1) * 32;
        for (int i = 0; i < 32; ++i) {
            const int low = (j & 1) ? (q[i] >> 4) : (q[i] & 0x0F);
            const int high = (qh[i] >> j) & 1;
            const int value = low | (high << 4);
            out[base + j * 32 + i] = scale * (float) value - minv;
        }
    }
}

__kernel void embedding_bf16_f32(
        __global const ushort * weights,
        __global const int * tokens,
        __global float * out,
        const int n_embd) {
    const int t = (int) get_global_id(0);
    const int i = (int) get_global_id(1);
    if (i < n_embd) {
        const uint bits = ((uint) weights[(size_t) tokens[t] * n_embd + i]) << 16;
        out[(size_t) t * n_embd + i] = as_float(bits);
    }
}

#ifdef ENABLE_FP16
__kernel void embedding_f16_f32(
        __global const half * weights,
        __global const int * tokens,
        __global float * out,
        const int n_embd) {
    const int t = (int) get_global_id(0);
    const int i = (int) get_global_id(1);
    if (i < n_embd) {
        out[(size_t) t * n_embd + i] =
            (float) weights[(size_t) tokens[t] * n_embd + i];
    }
}
#endif

__kernel void matvec_q4k_batch(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int x_offset) {
    const int row = (int) get_global_id(0);
    const int t = (int) get_global_id(1);
    const int rows = (int) get_global_size(0);
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) row * blocks * 144;
    const __global float * xrow = x + (size_t) (x_offset + t) * cols;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 144;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const float dmin = (float) vload_half(0, (const __global half *) (blk + 2));
        int sc[8];
        int mn[8];
        for (int j = 0; j < 4; ++j) {
            sc[j]     = (int) (blk[4 + j] & 0x3F);
            mn[j]     = (int) (blk[8 + j] & 0x3F);
            sc[j + 4] = (int) ((blk[12 + j] & 0x0F) | ((blk[4 + j] >> 2) & 0x30));
            mn[j + 4] = (int) ((blk[12 + j] >> 4)       | ((blk[8 + j] >> 2) & 0x30));
        }
        const __global uchar * qs = blk + 16;
        for (int j = 0; j < 8; ++j) {
            const float scale = d * (float) sc[j];
            const float minv = dmin * (float) mn[j];
            const __global uchar * q = qs + (j >> 1) * 32;
            const int offset = b * 256 + j * 32;
            for (int i = 0; i < 32; ++i) {
                const int value = (j & 1) ? (q[i] >> 4) : (q[i] & 0x0F);
                sum += (scale * (float) value - minv) * xrow[offset + i];
            }
        }
    }
    out[(size_t) t * rows + row] = sum;
}

__kernel void matvec_q5k_batch(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int x_offset) {
    const int row = (int) get_global_id(0);
    const int t = (int) get_global_id(1);
    const int rows = (int) get_global_size(0);
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) row * blocks * 176;
    const __global float * xrow = x + (size_t) (x_offset + t) * cols;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 176;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const float dmin = (float) vload_half(0, (const __global half *) (blk + 2));
        int sc[8];
        int mn[8];
        for (int j = 0; j < 4; ++j) {
            sc[j]     = (int) (blk[4 + j] & 0x3F);
            mn[j]     = (int) (blk[8 + j] & 0x3F);
            sc[j + 4] = (int) ((blk[12 + j] & 0x0F) | ((blk[4 + j] >> 2) & 0x30));
            mn[j + 4] = (int) ((blk[12 + j] >> 4)       | ((blk[8 + j] >> 2) & 0x30));
        }
        const __global uchar * qh = blk + 16;
        const __global uchar * qs = blk + 48;
        for (int j = 0; j < 8; ++j) {
            const float scale = d * (float) sc[j];
            const float minv = dmin * (float) mn[j];
            const __global uchar * q = qs + (j >> 1) * 32;
            const int offset = b * 256 + j * 32;
            for (int i = 0; i < 32; ++i) {
                const int low = (j & 1) ? (q[i] >> 4) : (q[i] & 0x0F);
                const int high = (qh[i] >> j) & 1;
                const int value = low | (high << 4);
                sum += (scale * (float) value - minv) * xrow[offset + i];
            }
        }
    }
    out[(size_t) t * rows + row] = sum;
}

#ifdef ENABLE_FP16
__kernel void matvec_f16_batch(
        __global const half * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int x_offset) {
    const int row = (int) get_global_id(0);
    const int t = (int) get_global_id(1);
    const int rows = (int) get_global_size(0);
    const __global half * wrow = weights + (size_t) row * cols;
    const __global float * xrow = x + (size_t) (x_offset + t) * cols;
    float sum = 0.0f;
    int i = 0;
    for (; i + 4 <= cols; i += 4) {
        const float4 w = convert_float4(vload_half4(0, wrow + i));
        sum += dot(w, vload4(0, xrow + i));
    }
    for (; i < cols; ++i) {
        sum += (float) wrow[i] * xrow[i];
    }
    out[(size_t) t * rows + row] = sum;
}
#endif

__kernel void matvec_bf16_batch(
        __global const ushort * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int x_offset) {
    const int row = (int) get_global_id(0);
    const int t = (int) get_global_id(1);
    const int rows = (int) get_global_size(0);
    const __global ushort * wrow = weights + (size_t) row * cols;
    const __global float * xrow = x + (size_t) (x_offset + t) * cols;
    float sum = 0.0f;
    for (int i = 0; i < cols; ++i) {
        sum += as_float(((uint) wrow[i]) << 16) * xrow[i];
    }
    out[(size_t) t * rows + row] = sum;
}

// H4c decode variant for Q4_K: one work item per row, both nibbles of a 32-byte
// region decoded in the same iteration. Each iteration consumes one uchar4 and
// two float4 activation loads, which replaces the 256 scalar steps per block.
__kernel void matvec_q4k_decode_vec(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols) {
    const int row = (int) get_global_id(0);
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) row * blocks * 144;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 144;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const float dmin = (float) vload_half(0, (const __global half *) (blk + 2));
        int sc[8];
        int mn[8];
        for (int j = 0; j < 4; ++j) {
            sc[j]     = (int) (blk[4 + j] & 0x3F);
            mn[j]     = (int) (blk[8 + j] & 0x3F);
            sc[j + 4] = (int) ((blk[12 + j] & 0x0F) | ((blk[4 + j] >> 2) & 0x30));
            mn[j + 4] = (int) ((blk[12 + j] >> 4)       | ((blk[8 + j] >> 2) & 0x30));
        }
        const __global uchar * qs = blk + 16;
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int even = pair * 2;
            const int odd = even + 1;
            const float scale0 = d * (float) sc[even];
            const float minv0 = dmin * (float) mn[even];
            const float scale1 = d * (float) sc[odd];
            const float minv1 = dmin * (float) mn[odd];
            const __global uchar * q = qs + pair * 32;
            const int offset = b * 256 + pair * 64;
            float partial0 = 0.0f;
            float partial1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; i += 4) {
                const int4 packed = convert_int4(vload4(0, q + i));
                const float4 low = convert_float4(packed & 0x0F) * scale0 - minv0;
                const float4 high = convert_float4((packed >> 4) & 0x0F) * scale1 - minv1;
                partial0 += dot(low, vload4(0, x + offset + i));
                partial1 += dot(high, vload4(0, x + offset + 32 + i));
            }
            sum += partial0 + partial1;
        }
    }
    out[row] = sum;
}

#ifdef cl_khr_subgroups
#ifdef IH_SMOLLM3_INTEL
// One SIMD8 subgroup consumes two GGUF rows. Read the 16-byte header
// cooperatively, then the four 32-byte stripes of packed nibbles. Both
// rows share the input loads and sums, retaining the SG8 accumulation order.
static float2 q4k_pair_sg8(__global const uint * row0, __global const uint * row1,
                          __global const float * x, const int blocks) {
    const int lane = get_sub_group_local_id();
    float sum[2] = {0.0f, 0.0f};
    for (int b = 0; b < blocks; ++b) {
        uint4 qs[2];
        float2 dm[2];
        uint sc0[2], mn0[2], sc1[2], mn1[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const __global uint * block = (r == 0 ? row0 : row1) + b * 36;
            qs[r] = intel_sub_group_block_read4(block + 4);
            const uint header = intel_sub_group_block_read(block);
            dm[r] = convert_float2(as_half2(sub_group_broadcast(header, 0)));
            const uint sc = sub_group_broadcast(header, 1);
            const uint mn = sub_group_broadcast(header, 2);
            const uint hi = sub_group_broadcast(header, 3);
            sc0[r] = sc & 0x3f3f3f3fu;
            mn0[r] = mn & 0x3f3f3f3fu;
            sc1[r] = (hi & 0x0f0f0f0fu) | ((sc >> 2) & 0x30303030u);
            mn1[r] = ((hi >> 4) & 0x0f0f0f0fu) | ((mn >> 2) & 0x30303030u);
        }
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int offset = b * 256 + pair * 64;
            const float4 x0 = vload4(lane, x + offset);
            const float4 x1 = vload4(lane, x + offset + 32);
            const float sum0 = x0.x + x0.y + x0.z + x0.w;
            const float sum1 = x1.x + x1.y + x1.z + x1.w;
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const uint packed = qs[r][pair];
                const float4 q0 = convert_float4(as_uchar4(packed & 0x0f0f0f0fu));
                const float4 q1 = convert_float4(as_uchar4((packed >> 4) & 0x0f0f0f0fu));
                const int shift = (pair & 1) * 16;
                const uint scales = (pair < 2 ? sc0[r] : sc1[r]) >> shift;
                const uint minima = (pair < 2 ? mn0[r] : mn1[r]) >> shift;
                const float scale0 = dm[r].x * (float) (scales & 255u);
                const float scale1 = dm[r].x * (float) ((scales >> 8) & 255u);
                const float min0 = dm[r].y * (float) (minima & 255u);
                const float min1 = dm[r].y * (float) ((minima >> 8) & 255u);
                sum[r] += scale0 * dot(q0, x0) - min0 * sum0;
                sum[r] += scale1 * dot(q1, x1) - min1 * sum1;
            }
        }
    }
    const float a = sub_group_reduce_add(sum[0]);
    const float b = sub_group_reduce_add(sum[1]);
    return (float2)(a, b);
}

static void q4k_write_pair(__global const uint * weights, __global const float * x,
                            __global float * out, const int cols, const size_t pair) {
    const int blocks = cols >> 8;
    const __global uint * row = weights + pair * 2 * blocks * 36;
    const float2 result = q4k_pair_sg8(row, row + blocks * 36, x, blocks);
    if (get_sub_group_local_id() == 0) vstore2(result, pair, out);
}

SG8
__kernel void matvec_q4k_pair_sg8(__global const uint * weights,
                                  __global const float * x, __global float * out,
                                  const int cols) {
    q4k_write_pair(weights, x, out, cols, get_group_id(0));
}

SG8
__kernel void qkv_q4k_pair_sg8(__global const uint * wq, __global const uint * wk,
                               __global const uint * wv, __global const float * x,
                               __global float * q, __global float * k, __global float * v,
                               const int cols, const int q_rows, const int kv_rows) {
    const int row = get_group_id(0) * 2;
    const int is_q = row < q_rows;
    const int is_k = row < q_rows + kv_rows;
    const int offset = is_q ? 0 : (is_k ? q_rows : q_rows + kv_rows);
    q4k_write_pair(is_q ? wq : (is_k ? wk : wv), x, is_q ? q : (is_k ? k : v),
                   cols, (row - offset) / 2);
}

// Q and K share the paired Q4_K path while V keeps its Q6_K block kernel.
// Splitting the projections is one extra dispatch, but avoids the generic SG8
// Q6_K path for the eighteen SmolLM3 layers whose V tensor is Q6_K.
SG8
__kernel void qk_q4k_pair_sg8(__global const uint * wq, __global const uint * wk,
                               __global const float * x, __global float * q,
                               __global float * k, const int cols, const int q_rows,
                               const int kv_rows) {
    const int row = get_group_id(0) * 2;
    const int is_q = row < q_rows;
    const int offset = is_q ? 0 : q_rows;
    q4k_write_pair(is_q ? wq : wk, x, is_q ? q : k, cols, (row - offset) / 2);
}

SG8
__kernel void swiglu_q4k_pair_sg8(__global const uint * gate, __global const uint * up,
                                  __global const float * x, __global float * out,
                                  const int cols) {
    const size_t row = get_global_id(0) >> 3;
    const int blocks = cols >> 8;
    const size_t offset = row * blocks * 36;
    const float2 gu = q4k_pair_sg8(gate + offset, up + offset, x, blocks);
    if (get_sub_group_local_id() == 0) out[row] = (gu.x / (1.0f + exp(-gu.x))) * gu.y;
}

// Four Q4_K rows per SG8 subgroup: two gate rows and the matching up rows.
// The activation blocks are decoded once for all four rows. Useful while the
// FFN hidden dimension is large enough to keep many subgroups resident.
static float4 q4k_quad_sg8(__global const uint * row0, __global const uint * row1,
                           __global const uint * row2, __global const uint * row3,
                           __global const float * x, const int blocks, const int step) {
    const int lane = get_sub_group_local_id();
    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < blocks; ++b) {
        uint4 qs[4];
        float2 dm[4];
        uint sc0[4], mn0[4], sc1[4], mn1[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const __global uint * block =
                (r == 0 ? row0 : (r == 1 ? row1 : (r == 2 ? row2 : row3))) + b * step;
            qs[r] = intel_sub_group_block_read4(block + 4);
            const uint header = intel_sub_group_block_read(block);
            dm[r] = convert_float2(as_half2(sub_group_broadcast(header, 0)));
            const uint sc = sub_group_broadcast(header, 1);
            const uint mn = sub_group_broadcast(header, 2);
            const uint hi = sub_group_broadcast(header, 3);
            sc0[r] = sc & 0x3f3f3f3fu;
            mn0[r] = mn & 0x3f3f3f3fu;
            sc1[r] = (hi & 0x0f0f0f0fu) | ((sc >> 2) & 0x30303030u);
            mn1[r] = ((hi >> 4) & 0x0f0f0f0fu) | ((mn >> 2) & 0x30303030u);
        }
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int offset = b * 256 + pair * 64;
            const float4 x0 = vload4(lane, x + offset);
            const float4 x1 = vload4(lane, x + offset + 32);
            const float sum0 = x0.x + x0.y + x0.z + x0.w;
            const float sum1 = x1.x + x1.y + x1.z + x1.w;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint packed = qs[r][pair];
                const float4 q0 = convert_float4(as_uchar4(packed & 0x0f0f0f0fu));
                const float4 q1 = convert_float4(as_uchar4((packed >> 4) & 0x0f0f0f0fu));
                const int shift = (pair & 1) * 16;
                const uint scales = (pair < 2 ? sc0[r] : sc1[r]) >> shift;
                const uint minima = (pair < 2 ? mn0[r] : mn1[r]) >> shift;
                const float scale0 = dm[r].x * (float) (scales & 255u);
                const float scale1 = dm[r].x * (float) ((scales >> 8) & 255u);
                const float min0 = dm[r].y * (float) (minima & 255u);
                const float min1 = dm[r].y * (float) ((minima >> 8) & 255u);
                sum[r] += scale0 * dot(q0, x0) - min0 * sum0;
                sum[r] += scale1 * dot(q1, x1) - min1 * sum1;
            }
        }
    }
    return (float4)(sub_group_reduce_add(sum[0]), sub_group_reduce_add(sum[1]),
                    sub_group_reduce_add(sum[2]), sub_group_reduce_add(sum[3]));
}

SG8
__kernel void swiglu_q4k_quad_sg8(__global const uint * gate, __global const uint * up,
                                  __global const float * x, __global float * out,
                                  const int cols, const int rows, const int interleaved) {
    const int row = (int) (get_global_id(0) >> 3) * 2;
    if (row >= rows) return;
    const bool has1 = row + 1 < rows;
    const int blocks = cols >> 8;
    const size_t stride = (size_t) blocks * 36;
    const __global uint * g0 = gate + (size_t)row * stride * (interleaved ? 2 : 1);
    const size_t next = interleaved ? 36 : stride;
    const __global uint * u0 = interleaved ? g0 + 72 : up + (size_t)row * stride;
    const float4 gu = q4k_quad_sg8(g0, has1 ? g0 + next : g0, u0, has1 ? u0 + next : u0,
                                    x, blocks, interleaved ? 144 : 36);
    if (get_sub_group_local_id() == 0) {
        out[row] = (gu.x / (1.0f + exp(-gu.x))) * gu.z;
        if (has1) out[row + 1] = (gu.y / (1.0f + exp(-gu.y))) * gu.w;
    }
}
#endif

// H4d subgroup variant for Q4_K: eight lanes own one row. Lane l handles
// elements 4l..4l+3 of every 32-element sub-block, so qs bytes are contiguous
// across the subgroup; each lane contributes to both nibbles of a pair.
SG8
__kernel void matvec_q4k_decode_sg8(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int rows) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    if (row >= rows) return;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) row * blocks * 144;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 144;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const float dmin = (float) vload_half(0, (const __global half *) (blk + 2));
        int sc[8];
        int mn[8];
        for (int j = 0; j < 4; ++j) {
            sc[j]     = (int) (blk[4 + j] & 0x3F);
            mn[j]     = (int) (blk[8 + j] & 0x3F);
            sc[j + 4] = (int) ((blk[12 + j] & 0x0F) | ((blk[4 + j] >> 2) & 0x30));
            mn[j + 4] = (int) ((blk[12 + j] >> 4)       | ((blk[8 + j] >> 2) & 0x30));
        }
        const __global uchar * qs = blk + 16;
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int even = pair * 2;
            const int odd = even + 1;
            const float scale0 = d * (float) sc[even];
            const float minv0 = dmin * (float) mn[even];
            const float scale1 = d * (float) sc[odd];
            const float minv1 = dmin * (float) mn[odd];
            const int4 packed = convert_int4(vload4(0, qs + pair * 32 + within));
            const int offset = b * 256 + pair * 64;
            const float4 xv0 = vload4(0, x + offset + within);
            const float4 xv1 = vload4(0, x + offset + 32 + within);
            const float dot0 = dot(convert_float4(packed & 0x0F), xv0);
            const float dot1 = dot(convert_float4((packed >> 4) & 0x0F), xv1);
            const float xsum0 = xv0.x + xv0.y + xv0.z + xv0.w;
            const float xsum1 = xv1.x + xv1.y + xv1.z + xv1.w;
            sum += scale0 * dot0 - minv0 * xsum0;
            sum += scale1 * dot1 - minv1 * xsum1;
        }
    }
    const float total = sub_group_reduce_add(sum);
    if (lane == 0) {
        out[row] = total;
    }
}

// Decode ILP variant for Q4_K. Eight independent accumulators (one per
// sub-block) remove the single `sum +=` dependency chain of the SG8 kernel and
// let the compiler overlap the next block's loads with the current maths.
SG8
__kernel void matvec_q4k_decode_sg8_ilp(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int rows) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    if (row >= rows) return;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) row * blocks * 144;
    float acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 144;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const float dmin = (float) vload_half(0, (const __global half *) (blk + 2));
        int sc[8];
        int mn[8];
        for (int j = 0; j < 4; ++j) {
            sc[j]     = (int) (blk[4 + j] & 0x3F);
            mn[j]     = (int) (blk[8 + j] & 0x3F);
            sc[j + 4] = (int) ((blk[12 + j] & 0x0F) | ((blk[4 + j] >> 2) & 0x30));
            mn[j + 4] = (int) ((blk[12 + j] >> 4)       | ((blk[8 + j] >> 2) & 0x30));
        }
        const __global uchar * qs = blk + 16;
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int even = pair * 2;
            const int odd = even + 1;
            const float scale0 = d * (float) sc[even];
            const float minv0 = dmin * (float) mn[even];
            const float scale1 = d * (float) sc[odd];
            const float minv1 = dmin * (float) mn[odd];
            const int4 packed = convert_int4(vload4(0, qs + pair * 32 + within));
            const int offset = b * 256 + pair * 64;
            const float4 xv0 = vload4(0, x + offset + within);
            const float4 xv1 = vload4(0, x + offset + 32 + within);
            const float dot0 = dot(convert_float4(packed & 0x0F), xv0);
            const float dot1 = dot(convert_float4((packed >> 4) & 0x0F), xv1);
            const float xsum0 = xv0.x + xv0.y + xv0.z + xv0.w;
            const float xsum1 = xv1.x + xv1.y + xv1.z + xv1.w;
            acc[even] += scale0 * dot0 - minv0 * xsum0;
            acc[odd] += scale1 * dot1 - minv1 * xsum1;
        }
    }
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) sum += acc[j];
    const float total = sub_group_reduce_add(sum);
    if (lane == 0) {
        out[row] = total;
    }
}

// G2.2: batched Q4_K SG8 decode. Weight bytes are decoded once per block and
// reused by every token vector.
SG8


#endif

// H4j: expert-slice variant for MoE down projections.
#ifdef cl_khr_subgroups
SG8
__kernel void matvec_q6k_expert_sg8(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int weight_offset) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) weight_offset + (size_t) row * blocks * 210;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 210;
        const __global uchar * ql = blk;
        const __global uchar * qh = blk + 128;
        const __global char * scales = (const __global char *) (blk + 192);
        const float d = (float) vload_half(0, (const __global half *) (blk + 208));
        const int offset = b * 256;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int4 qh4 = convert_int4(vload4(0, qh + g * 32 + within));
            const int4 qlA = convert_int4(vload4(0, ql + (g * 2) * 32 + within));
            const int4 qlB = convert_int4(vload4(0, ql + (g * 2 + 1) * 32 + within));
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int s = g * 4 + t;
                const float scale = (within < 16) ? d * (float) scales[s * 2]
                                                  : d * (float) scales[s * 2 + 1];
                const int4 ql4 = (t & 1) ? qlB : qlA;
                const int4 low = (t & 2) ? (ql4 >> 4) : (ql4 & 0x0F);
                const int4 value = (low | (((qh4 >> (t * 2)) & 0x03) << 4)) - 32;
                const float4 xv = vload4(0, x + offset + s * 32 + within);
                sum += scale * dot(convert_float4(value), xv);
            }
        }
    }
    const float total = sub_group_reduce_add(sum);
    if (lane == 0) {
        out[row] = total;
    }
}
#endif

// H4j: Q4_K expert-slice variant. Same accumulation as matvec_q4k_decode_sg8
// plus the expert weight offset; used by the operator gate and as the
// single-expert reference path.
#ifdef cl_khr_subgroups
SG8
__kernel void matvec_q4k_expert_sg8(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int weight_offset) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int blocks = cols >> 8;
    const __global uchar * base =
        weights + (size_t) weight_offset + (size_t) row * blocks * 144;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 144;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const float dmin = (float) vload_half(0, (const __global half *) (blk + 2));
        int sc[8];
        int mn[8];
        for (int j = 0; j < 4; ++j) {
            sc[j]     = (int) (blk[4 + j] & 0x3F);
            mn[j]     = (int) (blk[8 + j] & 0x3F);
            sc[j + 4] = (int) ((blk[12 + j] & 0x0F) | ((blk[4 + j] >> 2) & 0x30));
            mn[j + 4] = (int) ((blk[12 + j] >> 4)       | ((blk[8 + j] >> 2) & 0x30));
        }
        const __global uchar * qs = blk + 16;
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int even = pair * 2;
            const int odd = even + 1;
            const float scale0 = d * (float) sc[even];
            const float minv0 = dmin * (float) mn[even];
            const float scale1 = d * (float) sc[odd];
            const float minv1 = dmin * (float) mn[odd];
            const int4 packed = convert_int4(vload4(0, qs + pair * 32 + within));
            const int offset = b * 256 + pair * 64;
            const float4 xv0 = vload4(0, x + offset + within);
            const float4 xv1 = vload4(0, x + offset + 32 + within);
            const float dot0 = dot(convert_float4(packed & 0x0F), xv0);
            const float dot1 = dot(convert_float4((packed >> 4) & 0x0F), xv1);
            const float xsum0 = xv0.x + xv0.y + xv0.z + xv0.w;
            const float xsum1 = xv1.x + xv1.y + xv1.z + xv1.w;
            sum += scale0 * dot0 - minv0 * xsum0;
            sum += scale1 * dot1 - minv1 * xsum1;
        }
    }
    const float total = sub_group_reduce_add(sum);
    if (lane == 0) {
        out[row] = total;
    }
}
#endif

// Expert dot products for devices without sub-groups (for example NVIDIA
// Maxwell). Eight work-items cooperate on one row and reduce through local
// memory; the arithmetic per lane mirrors the SG8 software variant.
#ifndef cl_khr_subgroups
static float moe_dot_q4k_lane(const __global uchar * base, const __global float * xbase,
                              const int cols, const int within) {
    const int blocks = cols >> 8;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 144;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const float dmin = (float) vload_half(0, (const __global half *) (blk + 2));
        int sc[8];
        int mn[8];
        for (int j = 0; j < 4; ++j) {
            sc[j] = (int) (blk[4 + j] & 0x3F);
            mn[j] = (int) (blk[8 + j] & 0x3F);
            sc[j + 4] = (int) ((blk[12 + j] & 0x0F) | ((blk[4 + j] >> 2) & 0x30));
            mn[j + 4] = (int) ((blk[12 + j] >> 4) | ((blk[8 + j] >> 2) & 0x30));
        }
        const __global uchar * qs = blk + 16;
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int even = pair * 2;
            const int odd = even + 1;
            const float scale0 = d * (float) sc[even];
            const float minv0 = dmin * (float) mn[even];
            const float scale1 = d * (float) sc[odd];
            const float minv1 = dmin * (float) mn[odd];
            const int4 packed = convert_int4(vload4(0, qs + pair * 32 + within));
            const int offset = b * 256 + pair * 64;
            const float4 xv0 = vload4(0, xbase + offset + within);
            const float4 xv1 = vload4(0, xbase + offset + 32 + within);
            const float dot0 = dot(convert_float4(packed & 0x0F), xv0);
            const float dot1 = dot(convert_float4((packed >> 4) & 0x0F), xv1);
            const float xsum0 = xv0.x + xv0.y + xv0.z + xv0.w;
            const float xsum1 = xv1.x + xv1.y + xv1.z + xv1.w;
            sum += scale0 * dot0 - minv0 * xsum0;
            sum += scale1 * dot1 - minv1 * xsum1;
        }
    }
    return sum;
}

static float moe_dot_q6k_lane(const __global uchar * base, const __global float * xbase,
                              const int cols, const int within) {
    const int blocks = cols >> 8;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 210;
        const __global uchar * ql = blk;
        const __global uchar * qh = blk + 128;
        const __global char * scales = (const __global char *) (blk + 192);
        const float d = (float) vload_half(0, (const __global half *) (blk + 208));
        const int offset = b * 256;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int4 qh4 = convert_int4(vload4(0, qh + g * 32 + within));
            const int4 qlA = convert_int4(vload4(0, ql + (g * 2) * 32 + within));
            const int4 qlB = convert_int4(vload4(0, ql + (g * 2 + 1) * 32 + within));
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int s = g * 4 + t;
                const float scale = (within < 16) ? d * (float) scales[s * 2]
                                                  : d * (float) scales[s * 2 + 1];
                const int4 ql4 = (t & 1) ? qlB : qlA;
                const int4 low = (t & 2) ? (ql4 >> 4) : (ql4 & 0x0F);
                const int4 value = (low | (((qh4 >> (t * 2)) & 0x03) << 4)) - 32;
                const float4 xv = vload4(0, xbase + offset + s * 32 + within);
                sum += scale * dot(convert_float4(value), xv);
            }
        }
    }
    return sum;
}
#endif

// H4j: batched expert kernels, one dispatch for all selected experts.
#ifdef cl_khr_subgroups
SG8
__kernel void matvec_q4k_expert_batch(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        __global const int * expert_ids,
        const int expert_stride,
        const int x_stride) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int slot = (int) get_global_id(1);
    const int rows = (int) get_global_size(0) >> 3;
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) expert_ids[slot] * expert_stride + (size_t) row * blocks * 144;
    const __global float * xbase = x + (size_t) slot * x_stride;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 144;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const float dmin = (float) vload_half(0, (const __global half *) (blk + 2));
        int sc[8];
        int mn[8];
        for (int j = 0; j < 4; ++j) {
            sc[j]     = (int) (blk[4 + j] & 0x3F);
            mn[j]     = (int) (blk[8 + j] & 0x3F);
            sc[j + 4] = (int) ((blk[12 + j] & 0x0F) | ((blk[4 + j] >> 2) & 0x30));
            mn[j + 4] = (int) ((blk[12 + j] >> 4)       | ((blk[8 + j] >> 2) & 0x30));
        }
        const __global uchar * qs = blk + 16;
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int even = pair * 2;
            const int odd = even + 1;
            const float scale0 = d * (float) sc[even];
            const float minv0 = dmin * (float) mn[even];
            const float scale1 = d * (float) sc[odd];
            const float minv1 = dmin * (float) mn[odd];
            const int4 packed = convert_int4(vload4(0, qs + pair * 32 + within));
            const int offset = b * 256 + pair * 64;
            const float4 xv0 = vload4(0, xbase + offset + within);
            const float4 xv1 = vload4(0, xbase + offset + 32 + within);
            const float dot0 = dot(convert_float4(packed & 0x0F), xv0);
            const float dot1 = dot(convert_float4((packed >> 4) & 0x0F), xv1);
            const float xsum0 = xv0.x + xv0.y + xv0.z + xv0.w;
            const float xsum1 = xv1.x + xv1.y + xv1.z + xv1.w;
            sum += scale0 * dot0 - minv0 * xsum0;
            sum += scale1 * dot1 - minv1 * xsum1;
        }
    }
    const float total = sub_group_reduce_add(sum);
    if (lane == 0) {
        out[(size_t) slot * rows + row] = total;
    }
}

// G2.4: fused Q4_K expert gate+up with activation. Reads x once for both
// expert matrices and writes the activated product, replacing three launches.
SG8
__kernel void matvec_q4k_expert_gate_up_act(
        __global const uchar * gate_weights,
        __global const uchar * up_weights,
        __global const float * x,
        __global float * out,
        const int cols,
        __global const int * expert_ids,
        const int gate_stride,
        const int up_stride,
        const int x_stride,
        const int relu) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int slot = (int) get_global_id(1);
    const int rows = (int) get_global_size(0) >> 3;
    const int blocks = cols >> 8;
    const int expert = expert_ids[slot];
    const __global uchar * gate_base =
        gate_weights + (size_t) expert * gate_stride + (size_t) row * blocks * 144;
    const __global uchar * up_base =
        up_weights + (size_t) expert * up_stride + (size_t) row * blocks * 144;
    const __global float * xbase = x + (size_t) slot * x_stride;
    float sum_gate = 0.0f;
    float sum_up = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * gblk = gate_base + b * 144;
        const __global uchar * ublk = up_base + b * 144;
        const float gd = (float) vload_half(0, (const __global half *) gblk);
        const float gdm = (float) vload_half(0, (const __global half *) (gblk + 2));
        const float ud = (float) vload_half(0, (const __global half *) ublk);
        const float udm = (float) vload_half(0, (const __global half *) (ublk + 2));
        const __global uchar * gq = gblk + 16;
        const __global uchar * uq = ublk + 16;
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int even = pair * 2;
            const int odd = even + 1;
            int gsc[2];
            int gmn[2];
            int usc[2];
            int umn[2];
            #pragma unroll
            for (int side = 0; side < 2; ++side) {
                const int sub = pair * 2 + side;
                gsc[side] = sub < 4 ? (int) (gblk[4 + sub] & 0x3F)
                                    : (int) ((gblk[12 + sub - 4] & 0x0F) |
                                             ((gblk[4 + sub - 4] >> 2) & 0x30));
                gmn[side] = sub < 4 ? (int) (gblk[8 + sub] & 0x3F)
                                    : (int) ((gblk[12 + sub - 4] >> 4) |
                                             ((gblk[8 + sub - 4] >> 2) & 0x30));
                usc[side] = sub < 4 ? (int) (ublk[4 + sub] & 0x3F)
                                    : (int) ((ublk[12 + sub - 4] & 0x0F) |
                                             ((ublk[4 + sub - 4] >> 2) & 0x30));
                umn[side] = sub < 4 ? (int) (ublk[8 + sub] & 0x3F)
                                    : (int) ((ublk[12 + sub - 4] >> 4) |
                                             ((ublk[8 + sub - 4] >> 2) & 0x30));
            }
            const int4 gpacked = convert_int4(vload4(0, gq + pair * 32 + within));
            const int4 upacked = convert_int4(vload4(0, uq + pair * 32 + within));
            const int offset = b * 256 + pair * 64;
            const float4 xv0 = vload4(0, xbase + offset + within);
            const float4 xv1 = vload4(0, xbase + offset + 32 + within);
            const float4 gl0 = convert_float4(gpacked & 0x0F);
            const float4 gl1 = convert_float4((gpacked >> 4) & 0x0F);
            const float4 ul0 = convert_float4(upacked & 0x0F);
            const float4 ul1 = convert_float4((upacked >> 4) & 0x0F);
            const float xsum0 = xv0.x + xv0.y + xv0.z + xv0.w;
            const float xsum1 = xv1.x + xv1.y + xv1.z + xv1.w;
            const float g0 = gd * (float) gsc[0];
            const float g1 = gd * (float) gsc[1];
            const float gm0 = gdm * (float) gmn[0];
            const float gm1 = gdm * (float) gmn[1];
            const float u0 = ud * (float) usc[0];
            const float u1 = ud * (float) usc[1];
            const float um0 = udm * (float) umn[0];
            const float um1 = udm * (float) umn[1];
            sum_gate += g0 * dot(gl0, xv0) - gm0 * xsum0;
            sum_gate += g1 * dot(gl1, xv1) - gm1 * xsum1;
            sum_up += u0 * dot(ul0, xv0) - um0 * xsum0;
            sum_up += u1 * dot(ul1, xv1) - um1 * xsum1;
        }
    }
    const float gate = sub_group_reduce_add(sum_gate);
    const float up = sub_group_reduce_add(sum_up);
    if (lane == 0) {
        const float activated = relu != 0 ? max(gate, 0.0f)
                                          : gate / (1.0f + exp(-gate));
        out[(size_t) slot * rows + row] = activated * up;
    }
}

SG8
__kernel void matvec_q6k_expert_batch(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        __global const int * expert_ids,
        const int expert_stride,
        const int x_stride) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int slot = (int) get_global_id(1);
    const int rows = (int) get_global_size(0) >> 3;
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) expert_ids[slot] * expert_stride + (size_t) row * blocks * 210;
    const __global float * xbase = x + (size_t) slot * x_stride;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 210;
        const __global uchar * ql = blk;
        const __global uchar * qh = blk + 128;
        const __global char * scales = (const __global char *) (blk + 192);
        const float d = (float) vload_half(0, (const __global half *) (blk + 208));
        const int offset = b * 256;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int4 qh4 = convert_int4(vload4(0, qh + g * 32 + within));
            const int4 qlA = convert_int4(vload4(0, ql + (g * 2) * 32 + within));
            const int4 qlB = convert_int4(vload4(0, ql + (g * 2 + 1) * 32 + within));
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int s = g * 4 + t;
                const float scale = (within < 16) ? d * (float) scales[s * 2]
                                                  : d * (float) scales[s * 2 + 1];
                const int4 ql4 = (t & 1) ? qlB : qlA;
                const int4 low = (t & 2) ? (ql4 >> 4) : (ql4 & 0x0F);
                const int4 value = (low | (((qh4 >> (t * 2)) & 0x03) << 4)) - 32;
                const float4 xv = vload4(0, xbase + offset + s * 32 + within);
                sum += scale * dot(convert_float4(value), xv);
            }
        }
    }
    const float total = sub_group_reduce_add(sum);
    if (lane == 0) {
        out[(size_t) slot * rows + row] = total;
    }
}
#else
__kernel void matvec_q4k_expert_batch(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        __global const int * expert_ids,
        const int expert_stride,
        const int x_stride) {
    const int row = (int) get_group_id(0);
    const int lane = (int) get_local_id(0);
    const int within = lane * 4;
    const int slot = (int) get_global_id(1);
    const int rows = (int) get_num_groups(0);
    const int blocks = cols >> 8;
    const __global uchar * base =
        weights + (size_t) expert_ids[slot] * expert_stride + (size_t) row * blocks * 144;
    __local float scratch[8];
    scratch[lane] = moe_dot_q4k_lane(base, x + (size_t) slot * x_stride, cols, within);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = 4; stride > 0; stride >>= 1) {
        if (lane < stride) scratch[lane] += scratch[lane + stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0) out[(size_t) slot * rows + row] = scratch[0];
}

__kernel void matvec_q6k_expert_batch(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        __global const int * expert_ids,
        const int expert_stride,
        const int x_stride) {
    const int row = (int) get_group_id(0);
    const int lane = (int) get_local_id(0);
    const int within = lane * 4;
    const int slot = (int) get_global_id(1);
    const int rows = (int) get_num_groups(0);
    const int blocks = cols >> 8;
    const __global uchar * base =
        weights + (size_t) expert_ids[slot] * expert_stride + (size_t) row * blocks * 210;
    __local float scratch[8];
    scratch[lane] = moe_dot_q6k_lane(base, x + (size_t) slot * x_stride, cols, within);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = 4; stride > 0; stride >>= 1) {
        if (lane < stride) scratch[lane] += scratch[lane + stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0) out[(size_t) slot * rows + row] = scratch[0];
}
#endif

// H4k: grouped MoE prefill, one expert over its token subset.
#ifdef cl_khr_subgroups
SG8
__kernel void matvec_q4k_expert_tokens(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int expert_offset,
        __global const int * token_ids,
        const int x_stride,
        const int x_by_token) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int slot = (int) get_global_id(1);
    const int rows = (int) get_global_size(0) >> 3;
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) expert_offset + (size_t) row * blocks * 144;
    const __global float * xbase =
        x + (size_t) (x_by_token ? token_ids[slot] : slot) * x_stride;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 144;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const float dmin = (float) vload_half(0, (const __global half *) (blk + 2));
        int sc[8];
        int mn[8];
        for (int j = 0; j < 4; ++j) {
            sc[j]     = (int) (blk[4 + j] & 0x3F);
            mn[j]     = (int) (blk[8 + j] & 0x3F);
            sc[j + 4] = (int) ((blk[12 + j] & 0x0F) | ((blk[4 + j] >> 2) & 0x30));
            mn[j + 4] = (int) ((blk[12 + j] >> 4)       | ((blk[8 + j] >> 2) & 0x30));
        }
        const __global uchar * qs = blk + 16;
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int even = pair * 2;
            const int odd = even + 1;
            const float scale0 = d * (float) sc[even];
            const float minv0 = dmin * (float) mn[even];
            const float scale1 = d * (float) sc[odd];
            const float minv1 = dmin * (float) mn[odd];
            const int4 packed = convert_int4(vload4(0, qs + pair * 32 + within));
            const int offset = b * 256 + pair * 64;
            const float4 xv0 = vload4(0, xbase + offset + within);
            const float4 xv1 = vload4(0, xbase + offset + 32 + within);
            const float dot0 = dot(convert_float4(packed & 0x0F), xv0);
            const float dot1 = dot(convert_float4((packed >> 4) & 0x0F), xv1);
            const float xsum0 = xv0.x + xv0.y + xv0.z + xv0.w;
            const float xsum1 = xv1.x + xv1.y + xv1.z + xv1.w;
            sum += scale0 * dot0 - minv0 * xsum0;
            sum += scale1 * dot1 - minv1 * xsum1;
        }
    }
    const float total = sub_group_reduce_add(sum);
    if (lane == 0) {
        out[(size_t) slot * rows + row] = total;
    }
}

SG8
__kernel void matvec_q6k_expert_tokens(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int expert_offset,
        __global const int * token_ids,
        const int x_stride,
        const int x_by_token) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int slot = (int) get_global_id(1);
    const int rows = (int) get_global_size(0) >> 3;
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) expert_offset + (size_t) row * blocks * 210;
    const __global float * xbase =
        x + (size_t) (x_by_token ? token_ids[slot] : slot) * x_stride;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 210;
        const __global uchar * ql = blk;
        const __global uchar * qh = blk + 128;
        const __global char * scales = (const __global char *) (blk + 192);
        const float d = (float) vload_half(0, (const __global half *) (blk + 208));
        const int offset = b * 256;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int4 qh4 = convert_int4(vload4(0, qh + g * 32 + within));
            const int4 qlA = convert_int4(vload4(0, ql + (g * 2) * 32 + within));
            const int4 qlB = convert_int4(vload4(0, ql + (g * 2 + 1) * 32 + within));
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int s = g * 4 + t;
                const float scale = (within < 16) ? d * (float) scales[s * 2]
                                                  : d * (float) scales[s * 2 + 1];
                const int4 ql4 = (t & 1) ? qlB : qlA;
                const int4 low = (t & 2) ? (ql4 >> 4) : (ql4 & 0x0F);
                const int4 value = (low | (((qh4 >> (t * 2)) & 0x03) << 4)) - 32;
                const float4 xv = vload4(0, xbase + offset + s * 32 + within);
                sum += scale * dot(convert_float4(value), xv);
            }
        }
    }
    const float total = sub_group_reduce_add(sum);
    if (lane == 0) {
        out[(size_t) slot * rows + row] = total;
    }
}

// H4m: weight-reuse over four token slots. One workgroup column serves up to
// four tokens of the same expert, so each 256-element weight block is decoded
// once instead of once per token. The per-token accumulation order is
// identical to matvec_*_expert_tokens, so the result is bit-identical.
SG8
__kernel void matvec_q4k_expert_tokens_t4(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int expert_offset,
        __global const int * token_ids,
        const int x_stride,
        const int x_by_token,
        const int tokens) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int base_slot = (int) get_global_id(1) * 4;
    const int count = min(4, tokens - base_slot);
    if (count <= 0) {
        return;
    }
    const int rows = (int) get_global_size(0) >> 3;
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) expert_offset + (size_t) row * blocks * 144;
    const __global float * xs[4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int slot = min(base_slot + t, tokens - 1);
        xs[t] = x + (size_t) (x_by_token ? token_ids[slot] : slot) * x_stride;
    }
    if (count == 4) {
        const __global float * x0 = xs[0];
        const __global float * x1 = xs[1];
        const __global float * x2 = xs[2];
        const __global float * x3 = xs[3];
        float s0 = 0.0f;
        float s1 = 0.0f;
        float s2 = 0.0f;
        float s3 = 0.0f;
        for (int b = 0; b < blocks; ++b) {
            const __global uchar * blk = base + b * 144;
            const float d = (float) vload_half(0, (const __global half *) blk);
            const float dmin = (float) vload_half(0, (const __global half *) (blk + 2));
            int sc[8];
            int mn[8];
            for (int j = 0; j < 4; ++j) {
                sc[j]     = (int) (blk[4 + j] & 0x3F);
                mn[j]     = (int) (blk[8 + j] & 0x3F);
                sc[j + 4] = (int) ((blk[12 + j] & 0x0F) | ((blk[4 + j] >> 2) & 0x30));
                mn[j + 4] = (int) ((blk[12 + j] >> 4)       | ((blk[8 + j] >> 2) & 0x30));
            }
            const __global uchar * qs = blk + 16;
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const int even = pair * 2;
                const int odd = even + 1;
                const float scale0 = d * (float) sc[even];
                const float minv0 = dmin * (float) mn[even];
                const float scale1 = d * (float) sc[odd];
                const float minv1 = dmin * (float) mn[odd];
                const int4 packed = convert_int4(vload4(0, qs + pair * 32 + within));
                const int offset = b * 256 + pair * 64;
                #define IH_Q4K_T4_ACC(xp, acc)                                            \
                    do {                                                                  \
                        const float4 xv0 = vload4(0, (xp) + offset + within);             \
                        const float4 xv1 = vload4(0, (xp) + offset + 32 + within);        \
                        const float dot0 = dot(convert_float4(packed & 0x0F), xv0);       \
                        const float dot1 = dot(convert_float4((packed >> 4) & 0x0F), xv1);\
                        const float xs0 = xv0.x + xv0.y + xv0.z + xv0.w;                  \
                        const float xs1 = xv1.x + xv1.y + xv1.z + xv1.w;                  \
                        (acc) += scale0 * dot0 - minv0 * xs0;                             \
                        (acc) += scale1 * dot1 - minv1 * xs1;                             \
                    } while (0)
                IH_Q4K_T4_ACC(x0, s0);
                IH_Q4K_T4_ACC(x1, s1);
                IH_Q4K_T4_ACC(x2, s2);
                IH_Q4K_T4_ACC(x3, s3);
                #undef IH_Q4K_T4_ACC
            }
        }
        const float t0 = sub_group_reduce_add(s0);
        const float t1 = sub_group_reduce_add(s1);
        const float t2 = sub_group_reduce_add(s2);
        const float t3 = sub_group_reduce_add(s3);
        if (lane == 0) {
            out[(size_t) (base_slot + 0) * rows + row] = t0;
            out[(size_t) (base_slot + 1) * rows + row] = t1;
            out[(size_t) (base_slot + 2) * rows + row] = t2;
            out[(size_t) (base_slot + 3) * rows + row] = t3;
        }
        return;
    }

    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 144;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const float dmin = (float) vload_half(0, (const __global half *) (blk + 2));
        int sc[8];
        int mn[8];
        for (int j = 0; j < 4; ++j) {
            sc[j]     = (int) (blk[4 + j] & 0x3F);
            mn[j]     = (int) (blk[8 + j] & 0x3F);
            sc[j + 4] = (int) ((blk[12 + j] & 0x0F) | ((blk[4 + j] >> 2) & 0x30));
            mn[j + 4] = (int) ((blk[12 + j] >> 4)       | ((blk[8 + j] >> 2) & 0x30));
        }
        const __global uchar * qs = blk + 16;
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int even = pair * 2;
            const int odd = even + 1;
            const float scale0 = d * (float) sc[even];
            const float minv0 = dmin * (float) mn[even];
            const float scale1 = d * (float) sc[odd];
            const float minv1 = dmin * (float) mn[odd];
            const int4 packed = convert_int4(vload4(0, qs + pair * 32 + within));
            const int offset = b * 256 + pair * 64;
            for (int t = 0; t < count; ++t) {
                const float4 xv0 = vload4(0, xs[t] + offset + within);
                const float4 xv1 = vload4(0, xs[t] + offset + 32 + within);
                const float dot0 = dot(convert_float4(packed & 0x0F), xv0);
                const float dot1 = dot(convert_float4((packed >> 4) & 0x0F), xv1);
                const float xsum0 = xv0.x + xv0.y + xv0.z + xv0.w;
                const float xsum1 = xv1.x + xv1.y + xv1.z + xv1.w;
                sums[t] += scale0 * dot0 - minv0 * xsum0;
                sums[t] += scale1 * dot1 - minv1 * xsum1;
            }
        }
    }
    for (int t = 0; t < count; ++t) {
        const float total = sub_group_reduce_add(sums[t]);
        if (lane == 0) {
            out[(size_t) (base_slot + t) * rows + row] = total;
        }
    }
}

SG8
__kernel void matvec_q6k_expert_tokens_t4(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int expert_offset,
        __global const int * token_ids,
        const int x_stride,
        const int x_by_token,
        const int tokens) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int base_slot = (int) get_global_id(1) * 4;
    const int count = min(4, tokens - base_slot);
    if (count <= 0) {
        return;
    }
    const int rows = (int) get_global_size(0) >> 3;
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) expert_offset + (size_t) row * blocks * 210;
    const __global float * xs[4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int slot = min(base_slot + t, tokens - 1);
        xs[t] = x + (size_t) (x_by_token ? token_ids[slot] : slot) * x_stride;
    }
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 210;
        const __global uchar * ql = blk;
        const __global uchar * qh = blk + 128;
        const __global char * scales = (const __global char *) (blk + 192);
        const float d = (float) vload_half(0, (const __global half *) (blk + 208));
        const int offset = b * 256;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int4 qh4 = convert_int4(vload4(0, qh + g * 32 + within));
            const int4 qlA = convert_int4(vload4(0, ql + (g * 2) * 32 + within));
            const int4 qlB = convert_int4(vload4(0, ql + (g * 2 + 1) * 32 + within));
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int s = g * 4 + t;
                const float scale = (within < 16) ? d * (float) scales[s * 2]
                                                  : d * (float) scales[s * 2 + 1];
                const int4 ql4 = (t & 1) ? qlB : qlA;
                const int4 low = (t & 2) ? (ql4 >> 4) : (ql4 & 0x0F);
                const int4 value = (low | (((qh4 >> (t * 2)) & 0x03) << 4)) - 32;
                const float4 fvalue = convert_float4(value);
                for (int u = 0; u < count; ++u) {
                    const float4 xv = vload4(0, xs[u] + offset + s * 32 + within);
                    sums[u] += scale * dot(fvalue, xv);
                }
            }
        }
    }

    for (int t = 0; t < count; ++t) {
        const float total = sub_group_reduce_add(sums[t]);
        if (lane == 0) {
            out[(size_t) (base_slot + t) * rows + row] = total;
        }
    }
}

// Grouped MoE prefill: one launch covers every expert. The grid is
// (rows * 8, token tiles, experts); expert_offsets indexes one flat list of
// assignments ordered by expert. Empty experts and tiles return immediately.
SG8
__kernel void moe_grouped_gate_up_act_q4k(
        __global const uchar * gate_weights,
        __global const uchar * up_weights,
        __global const float * x,
        __global float * out,
        const int cols,
        __global const int * route_tokens,
        __global const int * expert_offsets,
        __global const int * block_experts,
        __global const int * block_offsets,
        const int gate_stride,
        const int up_stride,
        const int x_stride,
        const int relu) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int block = (int) get_global_id(1);
    const int expert = block_experts[block];
    const int start = expert_offsets[expert];
    const int n = expert_offsets[expert + 1] - start;
    const int base_slot = block_offsets[block];
    if (base_slot >= n) return;
    const int count = min(4, n - base_slot);
    const int rows = (int) get_global_size(0) >> 3;
    const int blocks = cols >> 8;
    const __global uchar * gate_base =
        gate_weights + (size_t) expert * gate_stride + (size_t) row * blocks * 144;
    const __global uchar * up_base =
        up_weights + (size_t) expert * up_stride + (size_t) row * blocks * 144;
    const __global float * xs[4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int slot = min(base_slot + t, n - 1);
        xs[t] = x + (size_t) route_tokens[start + slot] * x_stride;
    }
    float sg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float su[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * gblk = gate_base + b * 144;
        const __global uchar * ublk = up_base + b * 144;
        const float gd = (float) vload_half(0, (const __global half *) gblk);
        const float gdm = (float) vload_half(0, (const __global half *) (gblk + 2));
        const float ud = (float) vload_half(0, (const __global half *) ublk);
        const float udm = (float) vload_half(0, (const __global half *) (ublk + 2));
        int gsc[8];
        int gmn[8];
        int usc[8];
        int umn[8];
        for (int j = 0; j < 4; ++j) {
            gsc[j] = (int) (gblk[4 + j] & 0x3F);
            gmn[j] = (int) (gblk[8 + j] & 0x3F);
            gsc[j + 4] = (int) ((gblk[12 + j] & 0x0F) | ((gblk[4 + j] >> 2) & 0x30));
            gmn[j + 4] = (int) ((gblk[12 + j] >> 4) | ((gblk[8 + j] >> 2) & 0x30));
            usc[j] = (int) (ublk[4 + j] & 0x3F);
            umn[j] = (int) (ublk[8 + j] & 0x3F);
            usc[j + 4] = (int) ((ublk[12 + j] & 0x0F) | ((ublk[4 + j] >> 2) & 0x30));
            umn[j + 4] = (int) ((ublk[12 + j] >> 4) | ((ublk[8 + j] >> 2) & 0x30));
        }
        const __global uchar * gq = gblk + 16;
        const __global uchar * uq = ublk + 16;
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int even = pair * 2;
            const int odd = even + 1;
            const float gs0 = gd * (float) gsc[even];
            const float gm0 = gdm * (float) gmn[even];
            const float gs1 = gd * (float) gsc[odd];
            const float gm1 = gdm * (float) gmn[odd];
            const float us0 = ud * (float) usc[even];
            const float um0 = udm * (float) umn[even];
            const float us1 = ud * (float) usc[odd];
            const float um1 = udm * (float) umn[odd];
            const int4 gpacked = convert_int4(vload4(0, gq + pair * 32 + within));
            const int4 upacked = convert_int4(vload4(0, uq + pair * 32 + within));
            const int offset = b * 256 + pair * 64;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const __global float * xp = xs[t];
                const float4 xv0 = vload4(0, xp + offset + within);
                const float4 xv1 = vload4(0, xp + offset + 32 + within);
                const float xs0 = xv0.x + xv0.y + xv0.z + xv0.w;
                const float xs1 = xv1.x + xv1.y + xv1.z + xv1.w;
                sg[t] += gs0 * dot(convert_float4(gpacked & 0x0F), xv0) - gm0 * xs0;
                sg[t] += gs1 * dot(convert_float4((gpacked >> 4) & 0x0F), xv1) - gm1 * xs1;
                su[t] += us0 * dot(convert_float4(upacked & 0x0F), xv0) - um0 * xs0;
                su[t] += us1 * dot(convert_float4((upacked >> 4) & 0x0F), xv1) - um1 * xs1;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const float gate = sub_group_reduce_add(sg[t]);
        const float up = sub_group_reduce_add(su[t]);
        if (t < count && lane == 0) {
            const float activated = relu != 0 ? max(gate, 0.0f)
                                              : gate / (1.0f + exp(-gate));
            out[(size_t) (start + base_slot + t) * rows + row] = activated * up;
        }
    }
}

SG8
__kernel void moe_grouped_gate_up_act_q4k_t8(
        __global const uchar * gate_weights,
        __global const uchar * up_weights,
        __global const float * x,
        __global float * out,
        const int cols,
        __global const int * route_tokens,
        __global const int * expert_offsets,
        __global const int * block_experts,
        __global const int * block_offsets,
        const int gate_stride,
        const int up_stride,
        const int x_stride,
        const int relu) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int block = (int) get_global_id(1);
    const int expert = block_experts[block];
    const int start = expert_offsets[expert];
    const int n = expert_offsets[expert + 1] - start;
    const int base_slot = block_offsets[block];
    if (base_slot >= n) return;
    const int count = min(8, n - base_slot);
    const int rows = (int) get_global_size(0) >> 3;
    const int blocks = cols >> 8;
    const __global uchar * gate_base =
        gate_weights + (size_t) expert * gate_stride + (size_t) row * blocks * 144;
    const __global uchar * up_base =
        up_weights + (size_t) expert * up_stride + (size_t) row * blocks * 144;
    const __global float * xs[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int slot = min(base_slot + t, n - 1);
        xs[t] = x + (size_t) route_tokens[start + slot] * x_stride;
    }
    float sg[8];
    float su[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        sg[t] = 0.0f;
        su[t] = 0.0f;
    }
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * gblk = gate_base + b * 144;
        const __global uchar * ublk = up_base + b * 144;
        const float gd = (float) vload_half(0, (const __global half *) gblk);
        const float gdm = (float) vload_half(0, (const __global half *) (gblk + 2));
        const float ud = (float) vload_half(0, (const __global half *) ublk);
        const float udm = (float) vload_half(0, (const __global half *) (ublk + 2));
        int gsc[8];
        int gmn[8];
        int usc[8];
        int umn[8];
        for (int j = 0; j < 4; ++j) {
            gsc[j] = (int) (gblk[4 + j] & 0x3F);
            gmn[j] = (int) (gblk[8 + j] & 0x3F);
            gsc[j + 4] = (int) ((gblk[12 + j] & 0x0F) | ((gblk[4 + j] >> 2) & 0x30));
            gmn[j + 4] = (int) ((gblk[12 + j] >> 4) | ((gblk[8 + j] >> 2) & 0x30));
            usc[j] = (int) (ublk[4 + j] & 0x3F);
            umn[j] = (int) (ublk[8 + j] & 0x3F);
            usc[j + 4] = (int) ((ublk[12 + j] & 0x0F) | ((ublk[4 + j] >> 2) & 0x30));
            umn[j + 4] = (int) ((ublk[12 + j] >> 4) | ((ublk[8 + j] >> 2) & 0x30));
        }
        const __global uchar * gq = gblk + 16;
        const __global uchar * uq = ublk + 16;
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int even = pair * 2;
            const int odd = even + 1;
            const float gs0 = gd * (float) gsc[even];
            const float gm0 = gdm * (float) gmn[even];
            const float gs1 = gd * (float) gsc[odd];
            const float gm1 = gdm * (float) gmn[odd];
            const float us0 = ud * (float) usc[even];
            const float um0 = udm * (float) umn[even];
            const float us1 = ud * (float) usc[odd];
            const float um1 = udm * (float) umn[odd];
            const int4 gpacked = convert_int4(vload4(0, gq + pair * 32 + within));
            const int4 upacked = convert_int4(vload4(0, uq + pair * 32 + within));
            const int offset = b * 256 + pair * 64;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const __global float * xp = xs[t];
                const float4 xv0 = vload4(0, xp + offset + within);
                const float4 xv1 = vload4(0, xp + offset + 32 + within);
                const float xs0 = xv0.x + xv0.y + xv0.z + xv0.w;
                const float xs1 = xv1.x + xv1.y + xv1.z + xv1.w;
                sg[t] += gs0 * dot(convert_float4(gpacked & 0x0F), xv0) - gm0 * xs0;
                sg[t] += gs1 * dot(convert_float4((gpacked >> 4) & 0x0F), xv1) - gm1 * xs1;
                su[t] += us0 * dot(convert_float4(upacked & 0x0F), xv0) - um0 * xs0;
                su[t] += us1 * dot(convert_float4((upacked >> 4) & 0x0F), xv1) - um1 * xs1;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const float gate = sub_group_reduce_add(sg[t]);
        const float up = sub_group_reduce_add(su[t]);
        if (t < count && lane == 0) {
            const float activated = relu != 0 ? max(gate, 0.0f)
                                              : gate / (1.0f + exp(-gate));
            out[(size_t) (start + base_slot + t) * rows + row] = activated * up;
        }
    }
}

// Single projection over eight token slots. The gate and up projections are
// launched separately so each kernel keeps only eight accumulators; this avoids
// the register pressure of the fused T8 variant.
SG8
__kernel void moe_grouped_tokens_q4k_t8(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        __global const int * route_tokens,
        __global const int * expert_offsets,
        __global const int * block_experts,
        __global const int * block_offsets,
        const int expert_stride,
        const int x_stride) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int block = (int) get_global_id(1);
    const int expert = block_experts[block];
    const int start = expert_offsets[expert];
    const int n = expert_offsets[expert + 1] - start;
    const int base_slot = block_offsets[block];
    if (base_slot >= n) return;
    const int count = min(8, n - base_slot);
    const int rows = (int) get_global_size(0) >> 3;
    const int blocks = cols >> 8;
    const __global uchar * base =
        weights + (size_t) expert * expert_stride + (size_t) row * blocks * 144;
    const __global float * xs[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int slot = min(base_slot + t, n - 1);
        xs[t] = x + (size_t) route_tokens[start + slot] * x_stride;
    }
    float sums[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) sums[t] = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 144;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const float dm = (float) vload_half(0, (const __global half *) (blk + 2));
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            #pragma unroll
            for (int side = 0; side < 2; ++side) {
                const int sub = pair * 2 + side;
                const int offset = b * 256 + pair * 64 + side * 32 + within;
                const int4 packed = convert_int4(vload4(0, blk + 16 + pair * 32 + within));
                const int4 value = side ? ((packed >> 4) & 0x0F) : (packed & 0x0F);
                const int sc = sub < 4 ? (int) (blk[4 + sub] & 0x3F)
                                       : (int) ((blk[12 + sub - 4] & 0x0F) |
                                                ((blk[4 + sub - 4] >> 2) & 0x30));
                const int mn = sub < 4 ? (int) (blk[8 + sub] & 0x3F)
                                       : (int) ((blk[12 + sub - 4] >> 4) |
                                                ((blk[8 + sub - 4] >> 2) & 0x30));
                const float4 wv = d * (float) sc * convert_float4(value) -
                                  dm * (float) mn;
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const float4 xv =
                        vload4(0, xs[t] + offset);
                    sums[t] += dot(wv, xv);
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const float total = sub_group_reduce_add(sums[t]);
        if (t < count && lane == 0)
            out[(size_t) (start + base_slot + t) * rows + row] = total;
    }
}

SG8
__kernel void moe_grouped_down_q4k(
        __global const uchar * weights,
        __global const float * act,
        __global float * out,
        const int cols,
        __global const int * expert_offsets,
        __global const int * block_experts,
        __global const int * block_offsets,
        const int expert_stride,
        const int x_stride) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int block = (int) get_global_id(1);
    const int expert = block_experts[block];
    const int start = expert_offsets[expert];
    const int n = expert_offsets[expert + 1] - start;
    const int base_slot = block_offsets[block];
    if (base_slot >= n) return;
    const int count = min(4, n - base_slot);
    const int rows = (int) get_global_size(0) >> 3;
    const int blocks = cols >> 8;
    const __global uchar * base =
        weights + (size_t) expert * expert_stride + (size_t) row * blocks * 144;
    const __global float * xs[4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int slot = min(base_slot + t, n - 1);
        xs[t] = act + (size_t) (start + slot) * x_stride;
    }
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 144;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const float dmin = (float) vload_half(0, (const __global half *) (blk + 2));
        int sc[8];
        int mn[8];
        for (int j = 0; j < 4; ++j) {
            sc[j] = (int) (blk[4 + j] & 0x3F);
            mn[j] = (int) (blk[8 + j] & 0x3F);
            sc[j + 4] = (int) ((blk[12 + j] & 0x0F) | ((blk[4 + j] >> 2) & 0x30));
            mn[j + 4] = (int) ((blk[12 + j] >> 4) | ((blk[8 + j] >> 2) & 0x30));
        }
        const __global uchar * qs = blk + 16;
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int even = pair * 2;
            const int odd = even + 1;
            const float scale0 = d * (float) sc[even];
            const float minv0 = dmin * (float) mn[even];
            const float scale1 = d * (float) sc[odd];
            const float minv1 = dmin * (float) mn[odd];
            const int4 packed = convert_int4(vload4(0, qs + pair * 32 + within));
            const int offset = b * 256 + pair * 64;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const float4 xv0 = vload4(0, xs[t] + offset + within);
                const float4 xv1 = vload4(0, xs[t] + offset + 32 + within);
                sums[t] += scale0 * dot(convert_float4(packed & 0x0F), xv0) -
                           minv0 * (xv0.x + xv0.y + xv0.z + xv0.w);
                sums[t] += scale1 * dot(convert_float4((packed >> 4) & 0x0F), xv1) -
                           minv1 * (xv1.x + xv1.y + xv1.z + xv1.w);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const float total = sub_group_reduce_add(sums[t]);
        if (t < count && lane == 0)
            out[(size_t) (start + base_slot + t) * rows + row] = total;
    }
}

SG8
__kernel void moe_grouped_down_q6k(
        __global const uchar * weights,
        __global const float * act,
        __global float * out,
        const int cols,
        __global const int * expert_offsets,
        __global const int * block_experts,
        __global const int * block_offsets,
        const int expert_stride,
        const int x_stride) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int block = (int) get_global_id(1);
    const int expert = block_experts[block];
    const int start = expert_offsets[expert];
    const int n = expert_offsets[expert + 1] - start;
    const int base_slot = block_offsets[block];
    if (base_slot >= n) return;
    const int count = min(4, n - base_slot);
    const int rows = (int) get_global_size(0) >> 3;
    const int blocks = cols >> 8;
    const __global uchar * base =
        weights + (size_t) expert * expert_stride + (size_t) row * blocks * 210;
    const __global float * xs[4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int slot = min(base_slot + t, n - 1);
        xs[t] = act + (size_t) (start + slot) * x_stride;
    }
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 210;
        const __global uchar * ql = blk;
        const __global uchar * qh = blk + 128;
        const __global char * scales = (const __global char *) (blk + 192);
        const float d = (float) vload_half(0, (const __global half *) (blk + 208));
        const int offset = b * 256;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int4 qh4 = convert_int4(vload4(0, qh + g * 32 + within));
            const int4 qlA = convert_int4(vload4(0, ql + (g * 2) * 32 + within));
            const int4 qlB = convert_int4(vload4(0, ql + (g * 2 + 1) * 32 + within));
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int s = g * 4 + t;
                const float scale = (within < 16) ? d * (float) scales[s * 2]
                                                  : d * (float) scales[s * 2 + 1];
                const int4 ql4 = (t & 1) ? qlB : qlA;
                const int4 low = (t & 2) ? (ql4 >> 4) : (ql4 & 0x0F);
                const int4 value = (low | (((qh4 >> (t * 2)) & 0x03) << 4)) - 32;
                const float4 fvalue = convert_float4(value);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float4 xv = vload4(0, xs[u] + offset + s * 32 + within);
                    sums[u] += scale * dot(fvalue, xv);
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const float total = sub_group_reduce_add(sums[t]);
        if (t < count && lane == 0)
            out[(size_t) (start + base_slot + t) * rows + row] = total;
    }
}

// One work-item per (token, embedding dimension). It sums the K assignments of
// that token in the same expert order used by the per-expert scatter path.
__kernel void moe_grouped_reduce_f32(
        __global float * out,
        __global const float * partial,
        __global const int * token_slots,
        __global const float * token_weights,
        const int topk,
        const int n_embd) {
    const int dim = (int) get_global_id(0);
    const int token = (int) get_global_id(1);
    if (dim >= n_embd) return;
    float sum = 0.0f;
    for (int i = 0; i < topk; ++i) {
        const int slot = token_slots[token * topk + i];
        sum += partial[(size_t) slot * n_embd + dim] * token_weights[token * topk + i];
    }
    out[(size_t) token * n_embd + dim] = sum;
}

// H4n: eight token slots per workgroup column. Same per-token accumulation as
// the T4 kernel; weight blocks are decoded once for up to eight tokens.
SG8
__kernel void matvec_q4k_expert_tokens_t8(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int expert_offset,
        __global const int * token_ids,
        const int x_stride,
        const int x_by_token,
        const int tokens) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int base_slot = (int) get_global_id(1) * 8;
    const int count = min(8, tokens - base_slot);
    if (count <= 0) {
        return;
    }
    const int rows = (int) get_global_size(0) >> 3;
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) expert_offset + (size_t) row * blocks * 144;
    const __global float * xs[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int slot = min(base_slot + t, tokens - 1);
        xs[t] = x + (size_t) (x_by_token ? token_ids[slot] : slot) * x_stride;
    }
    if (count == 8) {
        const __global float * x0 = xs[0];
        const __global float * x1 = xs[1];
        const __global float * x2 = xs[2];
        const __global float * x3 = xs[3];
        const __global float * x4 = xs[4];
        const __global float * x5 = xs[5];
        const __global float * x6 = xs[6];
        const __global float * x7 = xs[7];
        float s0 = 0.0f;
        float s1 = 0.0f;
        float s2 = 0.0f;
        float s3 = 0.0f;
        float s4 = 0.0f;
        float s5 = 0.0f;
        float s6 = 0.0f;
        float s7 = 0.0f;
        for (int b = 0; b < blocks; ++b) {
            const __global uchar * blk = base + b * 144;
            const float d = (float) vload_half(0, (const __global half *) blk);
            const float dmin = (float) vload_half(0, (const __global half *) (blk + 2));
            int sc[8];
            int mn[8];
            for (int j = 0; j < 4; ++j) {
                sc[j]     = (int) (blk[4 + j] & 0x3F);
                mn[j]     = (int) (blk[8 + j] & 0x3F);
                sc[j + 4] = (int) ((blk[12 + j] & 0x0F) | ((blk[4 + j] >> 2) & 0x30));
                mn[j + 4] = (int) ((blk[12 + j] >> 4)       | ((blk[8 + j] >> 2) & 0x30));
            }
            const __global uchar * qs = blk + 16;
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const int even = pair * 2;
                const int odd = even + 1;
                const float scale0 = d * (float) sc[even];
                const float minv0 = dmin * (float) mn[even];
                const float scale1 = d * (float) sc[odd];
                const float minv1 = dmin * (float) mn[odd];
                const int4 packed = convert_int4(vload4(0, qs + pair * 32 + within));
                const int offset = b * 256 + pair * 64;
                #define IH_Q4K_T8_ACC(xp, acc)                                            \
                    do {                                                                  \
                        const float4 xv0 = vload4(0, (xp) + offset + within);             \
                        const float4 xv1 = vload4(0, (xp) + offset + 32 + within);        \
                        const float dot0 = dot(convert_float4(packed & 0x0F), xv0);       \
                        const float dot1 = dot(convert_float4((packed >> 4) & 0x0F), xv1);\
                        const float xs0 = xv0.x + xv0.y + xv0.z + xv0.w;                  \
                        const float xs1 = xv1.x + xv1.y + xv1.z + xv1.w;                  \
                        (acc) += scale0 * dot0 - minv0 * xs0;                             \
                        (acc) += scale1 * dot1 - minv1 * xs1;                             \
                    } while (0)
                IH_Q4K_T8_ACC(x0, s0);
                IH_Q4K_T8_ACC(x1, s1);
                IH_Q4K_T8_ACC(x2, s2);
                IH_Q4K_T8_ACC(x3, s3);
                IH_Q4K_T8_ACC(x4, s4);
                IH_Q4K_T8_ACC(x5, s5);
                IH_Q4K_T8_ACC(x6, s6);
                IH_Q4K_T8_ACC(x7, s7);
                #undef IH_Q4K_T8_ACC
            }
        }
        const float t0 = sub_group_reduce_add(s0);
        const float t1 = sub_group_reduce_add(s1);
        const float t2 = sub_group_reduce_add(s2);
        const float t3 = sub_group_reduce_add(s3);
        const float t4 = sub_group_reduce_add(s4);
        const float t5 = sub_group_reduce_add(s5);
        const float t6 = sub_group_reduce_add(s6);
        const float t7 = sub_group_reduce_add(s7);
        if (lane == 0) {
            out[(size_t) (base_slot + 0) * rows + row] = t0;
            out[(size_t) (base_slot + 1) * rows + row] = t1;
            out[(size_t) (base_slot + 2) * rows + row] = t2;
            out[(size_t) (base_slot + 3) * rows + row] = t3;
            out[(size_t) (base_slot + 4) * rows + row] = t4;
            out[(size_t) (base_slot + 5) * rows + row] = t5;
            out[(size_t) (base_slot + 6) * rows + row] = t6;
            out[(size_t) (base_slot + 7) * rows + row] = t7;
        }
        return;
    }

    float sums[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 144;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const float dmin = (float) vload_half(0, (const __global half *) (blk + 2));
        int sc[8];
        int mn[8];
        for (int j = 0; j < 4; ++j) {
            sc[j]     = (int) (blk[4 + j] & 0x3F);
            mn[j]     = (int) (blk[8 + j] & 0x3F);
            sc[j + 4] = (int) ((blk[12 + j] & 0x0F) | ((blk[4 + j] >> 2) & 0x30));
            mn[j + 4] = (int) ((blk[12 + j] >> 4)       | ((blk[8 + j] >> 2) & 0x30));
        }
        const __global uchar * qs = blk + 16;
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int even = pair * 2;
            const int odd = even + 1;
            const float scale0 = d * (float) sc[even];
            const float minv0 = dmin * (float) mn[even];
            const float scale1 = d * (float) sc[odd];
            const float minv1 = dmin * (float) mn[odd];
            const int4 packed = convert_int4(vload4(0, qs + pair * 32 + within));
            const int offset = b * 256 + pair * 64;
            for (int t = 0; t < count; ++t) {
                const float4 xv0 = vload4(0, xs[t] + offset + within);
                const float4 xv1 = vload4(0, xs[t] + offset + 32 + within);
                const float dot0 = dot(convert_float4(packed & 0x0F), xv0);
                const float dot1 = dot(convert_float4((packed >> 4) & 0x0F), xv1);
                const float xsum0 = xv0.x + xv0.y + xv0.z + xv0.w;
                const float xsum1 = xv1.x + xv1.y + xv1.z + xv1.w;
                sums[t] += scale0 * dot0 - minv0 * xsum0;
                sums[t] += scale1 * dot1 - minv1 * xsum1;
            }
        }
    }
    for (int t = 0; t < count; ++t) {
        const float total = sub_group_reduce_add(sums[t]);
        if (lane == 0) {
            out[(size_t) (base_slot + t) * rows + row] = total;
        }
    }
}

SG8
__kernel void matvec_q6k_expert_tokens_t8(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int expert_offset,
        __global const int * token_ids,
        const int x_stride,
        const int x_by_token,
        const int tokens) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int base_slot = (int) get_global_id(1) * 8;
    const int count = min(8, tokens - base_slot);
    if (count <= 0) {
        return;
    }
    const int rows = (int) get_global_size(0) >> 3;
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) expert_offset + (size_t) row * blocks * 210;
    const __global float * xs[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int slot = min(base_slot + t, tokens - 1);
        xs[t] = x + (size_t) (x_by_token ? token_ids[slot] : slot) * x_stride;
    }
    float sums[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 210;
        const __global uchar * ql = blk;
        const __global uchar * qh = blk + 128;
        const __global char * scales = (const __global char *) (blk + 192);
        const float d = (float) vload_half(0, (const __global half *) (blk + 208));
        const int offset = b * 256;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int4 qh4 = convert_int4(vload4(0, qh + g * 32 + within));
            const int4 qlA = convert_int4(vload4(0, ql + (g * 2) * 32 + within));
            const int4 qlB = convert_int4(vload4(0, ql + (g * 2 + 1) * 32 + within));
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int s = g * 4 + t;
                const float scale = (within < 16) ? d * (float) scales[s * 2]
                                                  : d * (float) scales[s * 2 + 1];
                const int4 ql4 = (t & 1) ? qlB : qlA;
                const int4 low = (t & 2) ? (ql4 >> 4) : (ql4 & 0x0F);
                const int4 value = (low | (((qh4 >> (t * 2)) & 0x03) << 4)) - 32;
                const float4 fvalue = convert_float4(value);
                for (int u = 0; u < count; ++u) {
                    const float4 xv = vload4(0, xs[u] + offset + s * 32 + within);
                    sums[u] += scale * dot(fvalue, xv);
                }
            }
        }
    }
    for (int t = 0; t < count; ++t) {
        const float total = sub_group_reduce_add(sums[t]);
        if (lane == 0) {
            out[(size_t) (base_slot + t) * rows + row] = total;
        }
    }
}
#else
__kernel void matvec_q4k_expert_tokens(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int expert_offset,
        __global const int * token_ids,
        const int x_stride,
        const int x_by_token) {
    const int row = (int) get_group_id(0);
    const int lane = (int) get_local_id(0);
    const int within = lane * 4;
    const int slot = (int) get_global_id(1);
    const int rows = (int) get_num_groups(0);
    const int blocks = cols >> 8;
    const __global uchar * base =
        weights + (size_t) expert_offset + (size_t) row * blocks * 144;
    const __global float * xbase =
        x + (size_t) (x_by_token ? token_ids[slot] : slot) * x_stride;
    __local float scratch[8];
    scratch[lane] = moe_dot_q4k_lane(base, xbase, cols, within);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = 4; stride > 0; stride >>= 1) {
        if (lane < stride) scratch[lane] += scratch[lane + stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0) out[(size_t) slot * rows + row] = scratch[0];
}

__kernel void matvec_q6k_expert_tokens(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int expert_offset,
        __global const int * token_ids,
        const int x_stride,
        const int x_by_token) {
    const int row = (int) get_group_id(0);
    const int lane = (int) get_local_id(0);
    const int within = lane * 4;
    const int slot = (int) get_global_id(1);
    const int rows = (int) get_num_groups(0);
    const int blocks = cols >> 8;
    const __global uchar * base =
        weights + (size_t) expert_offset + (size_t) row * blocks * 210;
    const __global float * xbase =
        x + (size_t) (x_by_token ? token_ids[slot] : slot) * x_stride;
    __local float scratch[8];
    scratch[lane] = moe_dot_q6k_lane(base, xbase, cols, within);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = 4; stride > 0; stride >>= 1) {
        if (lane < stride) scratch[lane] += scratch[lane + stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0) out[(size_t) slot * rows + row] = scratch[0];
}

// Fallback prefill with weight reuse: one workgroup column handles up to eight
// tokens of the same expert, so each quantised block is decoded once.
__kernel void matvec_q4k_expert_tokens_multi(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int expert_offset,
        __global const int * token_ids,
        const int x_stride,
        const int x_by_token,
        const int tokens) {
    const int row = (int) get_group_id(0);
    const int lane = (int) get_local_id(0);
    const int within = lane * 4;
    const int base_slot = (int) get_global_id(1) * 8;
    const int rows = (int) get_num_groups(0);
    const int count = min(8, tokens - base_slot);
    if (count <= 0) return;
    const int blocks = cols >> 8;
    const __global uchar * base =
        weights + (size_t) expert_offset + (size_t) row * blocks * 144;
    const __global float * xs[8];
    for (int u = 0; u < count; ++u) {
        const int slot = base_slot + u;
        xs[u] = x + (size_t) (x_by_token ? token_ids[slot] : slot) * x_stride;
    }
    float sums[8];
    for (int u = 0; u < 8; ++u) sums[u] = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 144;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const float dmin = (float) vload_half(0, (const __global half *) (blk + 2));
        int sc[8];
        int mn[8];
        for (int j = 0; j < 4; ++j) {
            sc[j] = (int) (blk[4 + j] & 0x3F);
            mn[j] = (int) (blk[8 + j] & 0x3F);
            sc[j + 4] = (int) ((blk[12 + j] & 0x0F) | ((blk[4 + j] >> 2) & 0x30));
            mn[j + 4] = (int) ((blk[12 + j] >> 4) | ((blk[8 + j] >> 2) & 0x30));
        }
        const __global uchar * qs = blk + 16;
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int even = pair * 2;
            const int odd = even + 1;
            const float scale0 = d * (float) sc[even];
            const float minv0 = dmin * (float) mn[even];
            const float scale1 = d * (float) sc[odd];
            const float minv1 = dmin * (float) mn[odd];
            const int4 packed = convert_int4(vload4(0, qs + pair * 32 + within));
            const int offset = b * 256 + pair * 64;
            const float4 q0 = convert_float4(packed & 0x0F);
            const float4 q1 = convert_float4((packed >> 4) & 0x0F);
            for (int u = 0; u < count; ++u) {
                const float4 xv0 = vload4(0, xs[u] + offset + within);
                const float4 xv1 = vload4(0, xs[u] + offset + 32 + within);
                const float dot0 = dot(q0, xv0);
                const float dot1 = dot(q1, xv1);
                const float xsum0 = xv0.x + xv0.y + xv0.z + xv0.w;
                const float xsum1 = xv1.x + xv1.y + xv1.z + xv1.w;
                sums[u] += scale0 * dot0 - minv0 * xsum0;
                sums[u] += scale1 * dot1 - minv1 * xsum1;
            }
        }
    }
    __local float scratch[8];
    for (int u = 0; u < count; ++u) {
        scratch[lane] = sums[u];
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int stride = 4; stride > 0; stride >>= 1) {
            if (lane < stride) scratch[lane] += scratch[lane + stride];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lane == 0) out[(size_t) (base_slot + u) * rows + row] = scratch[0];
    }
}

__kernel void matvec_q6k_expert_tokens_multi(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int expert_offset,
        __global const int * token_ids,
        const int x_stride,
        const int x_by_token,
        const int tokens) {
    const int row = (int) get_group_id(0);
    const int lane = (int) get_local_id(0);
    const int within = lane * 4;
    const int base_slot = (int) get_global_id(1) * 8;
    const int rows = (int) get_num_groups(0);
    const int count = min(8, tokens - base_slot);
    if (count <= 0) return;
    const int blocks = cols >> 8;
    const __global uchar * base =
        weights + (size_t) expert_offset + (size_t) row * blocks * 210;
    const __global float * xs[8];
    for (int u = 0; u < count; ++u) {
        const int slot = base_slot + u;
        xs[u] = x + (size_t) (x_by_token ? token_ids[slot] : slot) * x_stride;
    }
    float sums[8];
    for (int u = 0; u < 8; ++u) sums[u] = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 210;
        const __global uchar * ql = blk;
        const __global uchar * qh = blk + 128;
        const __global char * scales = (const __global char *) (blk + 192);
        const float d = (float) vload_half(0, (const __global half *) (blk + 208));
        const int offset = b * 256;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int4 qh4 = convert_int4(vload4(0, qh + g * 32 + within));
            const int4 qlA = convert_int4(vload4(0, ql + (g * 2) * 32 + within));
            const int4 qlB = convert_int4(vload4(0, ql + (g * 2 + 1) * 32 + within));
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int s = g * 4 + t;
                const float scale = (within < 16) ? d * (float) scales[s * 2]
                                                  : d * (float) scales[s * 2 + 1];
                const int4 ql4 = (t & 1) ? qlB : qlA;
                const int4 low = (t & 2) ? (ql4 >> 4) : (ql4 & 0x0F);
                const int4 value = (low | (((qh4 >> (t * 2)) & 0x03) << 4)) - 32;
                const float4 qf = convert_float4(value) * scale;
                for (int u = 0; u < count; ++u) {
                    const float4 xv = vload4(0, xs[u] + offset + s * 32 + within);
                    sums[u] += dot(qf, xv);
                }
            }
        }
    }
    __local float scratch[8];
    for (int u = 0; u < count; ++u) {
        scratch[lane] = sums[u];
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int stride = 4; stride > 0; stride >>= 1) {
            if (lane < stride) scratch[lane] += scratch[lane + stride];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lane == 0) out[(size_t) (base_slot + u) * rows + row] = scratch[0];
    }
}
#endif

__kernel void matvec_q6k_batch(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int x_offset) {
    const int row = (int) get_global_id(0);
    const int t = (int) get_global_id(1);
    const int rows = (int) get_global_size(0);
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) row * blocks * 210;
    const __global float * xrow = x + (size_t) (x_offset + t) * cols;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 210;
        const __global uchar * ql = blk;
        const __global uchar * qh = blk + 128;
        const __global char * scales = (const __global char *) (blk + 192);
        const float d = (float) vload_half(0, (const __global half *) (blk + 208));
        const int offset = b * 256;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int ql_base = (s >> 2) * 64 + (s & 1) * 32;
            const int qh_base = (s >> 2) * 32;
            const int qh_shift = (s & 3) * 2;
            const float scale0 = d * (float) scales[s * 2];
            const float scale1 = d * (float) scales[s * 2 + 1];
            #pragma unroll
            for (int i = 0; i < 32; i += 4) {
                const int4 ql4 = convert_int4(vload4(0, ql + ql_base + i));
                const int4 qh4 = convert_int4(vload4(0, qh + qh_base + i));
                const int4 low = (s & 2) ? (ql4 >> 4) : (ql4 & 0x0F);
                const int4 value = (low | (((qh4 >> qh_shift) & 0x03) << 4)) - 32;
                const float4 xv = vload4(0, xrow + offset + s * 32 + i);
                const float scale = (i < 16) ? scale0 : scale1;
                sum += scale * dot(convert_float4(value), xv);
            }
        }
    }
    out[(size_t) t * rows + row] = sum;
}

// H4c decode variant for Q6_K: one work item per row. Each sub-block keeps its
// own accumulator so the eight sub-blocks of a block do not form a single
// dependent chain, and the ql/qh bytes are consumed four at a time.
__kernel void matvec_q6k_decode_vec(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols) {
    const int row = (int) get_global_id(0);
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) row * blocks * 210;
    float acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        acc[j] = 0.0f;
    }
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 210;
        const __global uchar * ql = blk;
        const __global uchar * qh = blk + 128;
        const __global char * scales = (const __global char *) (blk + 192);
        const float d = (float) vload_half(0, (const __global half *) (blk + 208));
        const int offset = b * 256;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int ql_base = (s >> 2) * 64 + (s & 1) * 32;
            const int qh_base = (s >> 2) * 32;
            const int qh_shift = (s & 3) * 2;
            const float scale0 = d * (float) scales[s * 2];
            const float scale1 = d * (float) scales[s * 2 + 1];
            float partial0 = 0.0f;
            float partial1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; i += 4) {
                const int4 ql4 = convert_int4(vload4(0, ql + ql_base + i));
                const int4 qh4 = convert_int4(vload4(0, qh + qh_base + i));
                const int4 low = (s & 2) ? (ql4 >> 4) : (ql4 & 0x0F);
                const int4 value = (low | (((qh4 >> qh_shift) & 0x03) << 4)) - 32;
                const float4 xv = vload4(0, x + offset + s * 32 + i);
                const float scale = (i < 16) ? scale0 : scale1;
                if (i < 16) {
                    partial0 += scale * dot(convert_float4(value), xv);
                } else {
                    partial1 += scale * dot(convert_float4(value), xv);
                }
            }
            acc[s] += partial0 + partial1;
        }
    }
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sum += acc[j];
    }
    out[row] = sum;
}

#ifdef cl_khr_subgroups
// H4d subgroup variant for Q6_K: eight lanes own one row, each lane takes four
// consecutive elements per sub-block. ql and qh bytes are coalesced across the
// subgroup; the scale is lane-constant because 4 divides the 16-element group.
SG8
__kernel void matvec_q6k_decode_sg8(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int rows) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    if (row >= rows) return;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) row * blocks * 210;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 210;
        const __global uchar * ql = blk;
        const __global uchar * qh = blk + 128;
        const __global char * scales = (const __global char *) (blk + 192);
        const float d = (float) vload_half(0, (const __global half *) (blk + 208));
        const int offset = b * 256;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int4 qh4 = convert_int4(vload4(0, qh + g * 32 + within));
            const int4 qlA = convert_int4(vload4(0, ql + (g * 2) * 32 + within));
            const int4 qlB = convert_int4(vload4(0, ql + (g * 2 + 1) * 32 + within));
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int s = g * 4 + t;
                const float scale = (within < 16) ? d * (float) scales[s * 2]
                                                  : d * (float) scales[s * 2 + 1];
                const int4 ql4 = (t & 1) ? qlB : qlA;
                const int4 low = (t & 2) ? (ql4 >> 4) : (ql4 & 0x0F);
                const int4 value = (low | (((qh4 >> (t * 2)) & 0x03) << 4)) - 32;
                const float4 xv = vload4(0, x + offset + s * 32 + within);
                sum += scale * dot(convert_float4(value), xv);
            }
        }
    }
    const float total = sub_group_reduce_add(sum);
    if (lane == 0) {
        out[row] = total;
    }
}

// Decode ILP variant for Q6_K. The eight sub-blocks accumulate independently
// instead of feeding one `sum`, which hides FMA latency on the Q6_K unpack.
SG8
__kernel void matvec_q6k_decode_sg8_ilp(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int rows) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    if (row >= rows) return;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) row * blocks * 210;
    float acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 210;
        const __global uchar * ql = blk;
        const __global uchar * qh = blk + 128;
        const __global char * scales = (const __global char *) (blk + 192);
        const float d = (float) vload_half(0, (const __global half *) (blk + 208));
        const int offset = b * 256;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int4 qh4 = convert_int4(vload4(0, qh + g * 32 + within));
            const int4 qlA = convert_int4(vload4(0, ql + (g * 2) * 32 + within));
            const int4 qlB = convert_int4(vload4(0, ql + (g * 2 + 1) * 32 + within));
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int s = g * 4 + t;
                const float scale = (within < 16) ? d * (float) scales[s * 2]
                                                  : d * (float) scales[s * 2 + 1];
                const int4 ql4 = (t & 1) ? qlB : qlA;
                const int4 low = (t & 2) ? (ql4 >> 4) : (ql4 & 0x0F);
                const int4 value = (low | (((qh4 >> (t * 2)) & 0x03) << 4)) - 32;
                const float4 xv = vload4(0, x + offset + s * 32 + within);
                acc[s] += scale * dot(convert_float4(value), xv);
            }
        }
    }
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) sum += acc[j];
    const float total = sub_group_reduce_add(sum);
    if (lane == 0) {
        out[row] = total;
    }
}

#ifdef IH_SMOLLM3_INTEL
// Q6_K has 128 low bytes, 64 high bytes, 16 signed scales and one half.
// The stride is 210 bytes. On odd blocks start the uint reads two bytes
// earlier, then shift the three 64-byte stripes back into place in registers.
// Only the last ushort is missing. Load it directly, inside the same block.
SG16
__kernel void matvec_q6k_block_sg16(
        __global const uchar * weights, __global const float * x, __global float * out,
        const int cols, const int rows, const int packed) {
    const int row = get_global_id(0) >> 4;
    if (row >= rows) return;
    const int lane = get_sub_group_local_id();
    const int blocks = cols >> 8;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < blocks; ++b) {
        const size_t index = (size_t) row * blocks + b;
        const dense_q6 q6 = dense_q6_at(weights, index, packed);
        const __global uchar * block = q6.bits;
        const int odd = !packed && (index & 1);
        const __global uint * words = (const __global uint *)(block - 2 * odd);
        uint2 lo = intel_sub_group_block_read2(words);
        uint high = intel_sub_group_block_read(words + 32);
        if (odd) {
            const uint last = *((const __global ushort *)(block + 190));
            const uint a = (lo.x >> 16) | (intel_sub_group_shuffle_down(lo.x, lo.y, 1) << 16);
            const uint b1 = (lo.y >> 16) | (intel_sub_group_shuffle_down(lo.y, high, 1) << 16);
            high = (high >> 16) | (intel_sub_group_shuffle_down(high, last, 1) << 16);
            lo = (uint2)(a, b1);
        }
        const uint hi0 = intel_sub_group_shuffle(high, lane & 7);
        const uint hi1 = intel_sub_group_shuffle(high, (lane & 7) + 8);
        const __global char * scales = q6.scales;
        const float d = q6.d;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int shift = (p & 1) * 4 + (lane >> 3) * 2;
            const uint low = (lo[p >> 1] >> ((p & 1) * 4)) & 0x0f0f0f0fu;
            const uint top = (((p < 2 ? hi0 : hi1) >> shift) & 0x03030303u) << 4;
            const int4 value = convert_int4(as_uchar4(low | top)) - 32;
            const float scale = d * (float) scales[p * 4 + (lane >> 2)];
            const float4 xv = vload4(lane, x + b * 256 + p * 64);
            acc[p] += scale * dot(convert_float4(value), xv);
        }
    }
    const float total = sub_group_reduce_add(acc[0] + acc[1] + acc[2] + acc[3]);
    if (lane == 0) out[row] = total;
}
#endif

// Decode SG16 candidate for Q6_K. Sixteen lanes own one row and process two
// consecutive 32-element sub-blocks at once: lanes 0-7 take the lower sub-block
// and lanes 8-15 the upper one, so each iteration covers 64 elements. The qh
// bytes are read by both halves (redundant but small) and x stays contiguous.
SG16
__kernel void matvec_q6k_decode_sg16(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int rows) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 4;
    if (row >= rows) return;
    const int lane = gid & 15;
    const int within = (lane & 7) * 4;
    const int hi = lane >> 3;
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) row * blocks * 210;
    float acc[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 210;
        const __global uchar * ql = blk;
        const __global uchar * qh = blk + 128;
        const __global char * scales = (const __global char *) (blk + 192);
        const float d = (float) vload_half(0, (const __global half *) (blk + 208));
        const int offset = b * 256;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int s = p * 2 + hi;
            const int ql_base = (s >> 2) * 64 + (s & 1) * 32;
            const int qh_base = (s >> 2) * 32;
            const int qh_shift = (s & 3) * 2;
            const float scale = (within < 16) ? d * (float) scales[s * 2]
                                              : d * (float) scales[s * 2 + 1];
            const int4 ql4 = convert_int4(vload4(0, ql + ql_base + within));
            const int4 qh4 = convert_int4(vload4(0, qh + qh_base + within));
            const int4 low = (s & 2) ? (ql4 >> 4) : (ql4 & 0x0F);
            const int4 value = (low | (((qh4 >> qh_shift) & 0x03) << 4)) - 32;
            const float4 xv = vload4(0, x + offset + s * 32 + within);
            acc[p] += scale * dot(convert_float4(value), xv);
        }
    }
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) sum += acc[j];
    const float total = sub_group_reduce_add(sum);
    if (lane == 0) {
        out[row] = total;
    }
}

// G2.2: batched Q6_K SG8 decode, one weight decode per block for all tokens.
SG8

#ifdef cl_khr_subgroups
// G2.2 fixed-token SG8 batch kernels (no predicated token lanes).

SG8
__kernel void matvec_q8_0_decode_sg8_batch_t2(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int rows) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    if (row >= rows) return;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int blocks = cols >> 5;
    const __global uchar * base = weights + (size_t) row * blocks * 34;
    float sums[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) sums[j] = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 34;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const __global char * q = (const __global char *) (blk + 2);
        const int4 packed = convert_int4(vload4(0, q + within));
        const float4 vf = convert_float4(packed);
        const int offset = b * 32 + within;
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const float4 xv = vload4(0, x + (size_t) t * cols + offset);
            sums[t] += d * dot(vf, xv);
        }
    }
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const float total = sub_group_reduce_add(sums[t]);
        if (lane == 0) out[(size_t) t * rows + row] = total;
    }
}

// The interleaved SwiGLU buffer exposes gate (view 1) and up (view 2).
// View 0 indexes the original GGUF, also used by other models and DSpark.
static __global const uchar * q4_row(__global const uchar * weights, int row,
                                      int blocks, int view) {
    const size_t first = view ? (size_t)(row / 2) * blocks * 4 + 2 * (view - 1) + (row & 1)
                              : (size_t)row * blocks;
    return weights + first * 144;
}

SG8
__kernel void matvec_q4k_decode_sg8_batch_t2(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int rows,
        const int layout) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    if (row >= rows) return;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int blocks = cols >> 8;
    const __global uchar * base = q4_row(weights, row, blocks, layout);
    float sums[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) sums[j] = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * (layout ? 576 : 144);
        const float d = (float) vload_half(0, (const __global half *) blk);
        const float dmin = (float) vload_half(0, (const __global half *) (blk + 2));
        int sc[8];
        int mn[8];
        for (int j = 0; j < 4; ++j) {
            sc[j]     = (int) (blk[4 + j] & 0x3F);
            mn[j]     = (int) (blk[8 + j] & 0x3F);
            sc[j + 4] = (int) ((blk[12 + j] & 0x0F) | ((blk[4 + j] >> 2) & 0x30));
            mn[j + 4] = (int) ((blk[12 + j] >> 4)       | ((blk[8 + j] >> 2) & 0x30));
        }
        const __global uchar * qs = blk + 16;
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            for (int side = 0; side < 2; ++side) {
                const int sub = pair * 2 + side;
                const float scale = d * (float) sc[sub];
                const float minv = dmin * (float) mn[sub];
                const int4 packed = convert_int4(vload4(0, qs + pair * 32 + within));
                const int4 value = side ? ((packed >> 4) & 0x0F) : (packed & 0x0F);
                const float4 vf = convert_float4(value);
                const int offset = b * 256 + pair * 64 + side * 32 + within;
                #pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const float4 xv = vload4(0, x + (size_t) t * cols + offset);
                    sums[t] += scale * dot(vf, xv) -
                               minv * (xv.x + xv.y + xv.z + xv.w);
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const float total = sub_group_reduce_add(sums[t]);
        if (lane == 0) out[(size_t) t * rows + row] = total;
    }
}

SG8
__kernel void matvec_q6k_decode_sg8_batch_t2(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int rows,
        const int layout) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    if (row >= rows) return;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int blocks = cols >> 8;
    float sums[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) sums[j] = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const dense_q6 blk = dense_q6_at(weights, (size_t)row * blocks + b, layout);
        const __global uchar * ql = blk.bits;
        const __global uchar * qh = ql + 128;
        const __global char * scales = blk.scales;
        const float d = blk.d;
        const int offset = b * 256;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int4 qh4 = convert_int4(vload4(0, qh + g * 32 + within));
            const int4 qlA = convert_int4(vload4(0, ql + (g * 2) * 32 + within));
            const int4 qlB = convert_int4(vload4(0, ql + (g * 2 + 1) * 32 + within));
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int s = g * 4 + t;
                const float scale = (within < 16) ? d * (float) scales[s * 2]
                                                  : d * (float) scales[s * 2 + 1];
                const int4 ql4 = (t & 1) ? qlB : qlA;
                const int4 low = (t & 2) ? (ql4 >> 4) : (ql4 & 0x0F);
                const int4 value = (low | (((qh4 >> (t * 2)) & 0x03) << 4)) - 32;
                const float4 vf = convert_float4(value);
                const int element = offset + s * 32 + within;
                #pragma unroll
                for (int token = 0; token < 2; ++token) {
                    const float4 xv = vload4(0, x + (size_t) token * cols + element);
                    sums[token] += scale * dot(vf, xv);
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const float total = sub_group_reduce_add(sums[t]);
        if (lane == 0) out[(size_t) t * rows + row] = total;
    }
}

SG8
__kernel void matvec_q8_0_decode_sg8_batch_t4(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int rows,
        const int x_offset,
        const int out_offset) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    if (row >= rows) return;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int blocks = cols >> 5;
    const __global uchar * base = weights + (size_t) row * blocks * 34;
    float sums[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) sums[j] = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 34;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const __global char * q = (const __global char *) (blk + 2);
        const int4 packed = convert_int4(vload4(0, q + within));
        const float4 vf = convert_float4(packed);
        const int offset = b * 32 + within;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const float4 xv = vload4(0, x + (size_t) (x_offset + t) * cols + offset);
            sums[t] += d * dot(vf, xv);
        }
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const float total = sub_group_reduce_add(sums[t]);
        if (lane == 0) out[(size_t) (out_offset + t) * rows + row] = total;
    }
}

SG8
__kernel void matvec_q4k_decode_sg8_batch_t4(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int rows,
        const int x_offset,
        const int out_offset) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    if (row >= rows) return;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) row * blocks * 144;
    float sums[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) sums[j] = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 144;
        const float d = (float) vload_half(0, (const __global half *) blk);
        const float dmin = (float) vload_half(0, (const __global half *) (blk + 2));
        int sc[8];
        int mn[8];
        for (int j = 0; j < 4; ++j) {
            sc[j]     = (int) (blk[4 + j] & 0x3F);
            mn[j]     = (int) (blk[8 + j] & 0x3F);
            sc[j + 4] = (int) ((blk[12 + j] & 0x0F) | ((blk[4 + j] >> 2) & 0x30));
            mn[j + 4] = (int) ((blk[12 + j] >> 4)       | ((blk[8 + j] >> 2) & 0x30));
        }
        const __global uchar * qs = blk + 16;
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            for (int side = 0; side < 2; ++side) {
                const int sub = pair * 2 + side;
                const float scale = d * (float) sc[sub];
                const float minv = dmin * (float) mn[sub];
                const int4 packed = convert_int4(vload4(0, qs + pair * 32 + within));
                const int4 value = side ? ((packed >> 4) & 0x0F) : (packed & 0x0F);
                const float4 vf = convert_float4(value);
                const int offset = b * 256 + pair * 64 + side * 32 + within;
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const float4 xv = vload4(0, x + (size_t) (x_offset + t) * cols + offset);
                    sums[t] += scale * dot(vf, xv) -
                               minv * (xv.x + xv.y + xv.z + xv.w);
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const float total = sub_group_reduce_add(sums[t]);
        if (lane == 0) out[(size_t) (out_offset + t) * rows + row] = total;
    }
}

SG8
__kernel void matvec_q6k_decode_sg8_batch_t4(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int rows,
        const int x_offset,
        const int out_offset) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    if (row >= rows) return;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) row * blocks * 210;
    float sums[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) sums[j] = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk = base + b * 210;
        const __global uchar * ql = blk;
        const __global uchar * qh = blk + 128;
        const __global char * scales = (const __global char *) (blk + 192);
        const float d = (float) vload_half(0, (const __global half *) (blk + 208));
        const int offset = b * 256;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int4 qh4 = convert_int4(vload4(0, qh + g * 32 + within));
            const int4 qlA = convert_int4(vload4(0, ql + (g * 2) * 32 + within));
            const int4 qlB = convert_int4(vload4(0, ql + (g * 2 + 1) * 32 + within));
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int s = g * 4 + t;
                const float scale = (within < 16) ? d * (float) scales[s * 2]
                                                  : d * (float) scales[s * 2 + 1];
                const int4 ql4 = (t & 1) ? qlB : qlA;
                const int4 low = (t & 2) ? (ql4 >> 4) : (ql4 & 0x0F);
                const int4 value = (low | (((qh4 >> (t * 2)) & 0x03) << 4)) - 32;
                const float4 vf = convert_float4(value);
                const int element = offset + s * 32 + within;
                #pragma unroll
                for (int token = 0; token < 4; ++token) {
                    const float4 xv = vload4(0, x + (size_t) (x_offset + token) * cols + element);
                    sums[token] += scale * dot(vf, xv);
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const float total = sub_group_reduce_add(sums[t]);
        if (lane == 0) out[(size_t) (out_offset + t) * rows + row] = total;
    }
}

// G2.2r: four rows per subgroup. The four token vectors of a sub-block are
// loaded once into registers and reused across four weight rows, cutting the
// activation load traffic ~4x. Weights are still read exactly once per block.
#define Q4K_SC(BLK, SUB) ((SUB) < 4 ? ((int) ((BLK)[4 + (SUB)] & 0x3F)) \
    : ((int) ((BLK)[12 + (SUB) - 4] & 0x0F) | ((int) ((BLK)[4 + (SUB) - 4] >> 2) & 0x30)))
#define Q4K_MN(BLK, SUB) ((SUB) < 4 ? ((int) ((BLK)[8 + (SUB)] & 0x3F)) \
    : ((int) ((BLK)[12 + (SUB) - 4] >> 4) | ((int) ((BLK)[8 + (SUB) - 4] >> 2) & 0x30)))

SG8
__kernel void matvec_q4k_decode_sg8_batch_t4_r4(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int rows,
        const int x_offset,
        const int out_offset,
        const int layout) {
    const int gid = (int) get_global_id(0);
    const int group = gid >> 3;
    const int row0 = group * 4;
    if (row0 >= rows) return;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int blocks = cols >> 8;
    const bool v0 = row0 + 0 < rows;
    const bool v1 = row0 + 1 < rows;
    const bool v2 = row0 + 2 < rows;
    const bool v3 = row0 + 3 < rows;
    const __global uchar * base0 = q4_row(weights, row0 + 0, blocks, layout);
    const __global uchar * base1 = v1 ? q4_row(weights, row0 + 1, blocks, layout) : base0;
    const __global uchar * base2 = v2 ? q4_row(weights, row0 + 2, blocks, layout) : base0;
    const __global uchar * base3 = v3 ? q4_row(weights, row0 + 3, blocks, layout) : base0;
    float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
    float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
    float s20 = 0.0f, s21 = 0.0f, s22 = 0.0f, s23 = 0.0f;
    float s30 = 0.0f, s31 = 0.0f, s32 = 0.0f, s33 = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk0 = base0 + b * (layout ? 576 : 144);
        const __global uchar * blk1 = base1 + b * (layout ? 576 : 144);
        const __global uchar * blk2 = base2 + b * (layout ? 576 : 144);
        const __global uchar * blk3 = base3 + b * (layout ? 576 : 144);
        const float d0 = (float) vload_half(0, (const __global half *) blk0);
        const float dm0 = (float) vload_half(0, (const __global half *) (blk0 + 2));
        const float d1 = (float) vload_half(0, (const __global half *) blk1);
        const float dm1 = (float) vload_half(0, (const __global half *) (blk1 + 2));
        const float d2 = (float) vload_half(0, (const __global half *) blk2);
        const float dm2 = (float) vload_half(0, (const __global half *) (blk2 + 2));
        const float d3 = (float) vload_half(0, (const __global half *) blk3);
        const float dm3 = (float) vload_half(0, (const __global half *) (blk3 + 2));
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            for (int side = 0; side < 2; ++side) {
                const int sub = pair * 2 + side;
                const int offset = b * 256 + pair * 64 + side * 32 + within;
                const float4 x0 = vload4(0, x + (size_t) (x_offset + 0) * cols + offset);
                const float4 x1 = vload4(0, x + (size_t) (x_offset + 1) * cols + offset);
                const float4 x2 = vload4(0, x + (size_t) (x_offset + 2) * cols + offset);
                const float4 x3 = vload4(0, x + (size_t) (x_offset + 3) * cols + offset);
                if (v0) {
                    const int4 packed = convert_int4(vload4(0, blk0 + 16 + pair * 32 + within));
                    const int4 value = side ? ((packed >> 4) & 0x0F) : (packed & 0x0F);
                    const float4 wv = d0 * (float) Q4K_SC(blk0, sub) * convert_float4(value) -
                                      dm0 * (float) Q4K_MN(blk0, sub);
                    s00 += dot(wv, x0);
                    s01 += dot(wv, x1);
                    s02 += dot(wv, x2);
                    s03 += dot(wv, x3);
                }
                if (v1) {
                    const int4 packed = convert_int4(vload4(0, blk1 + 16 + pair * 32 + within));
                    const int4 value = side ? ((packed >> 4) & 0x0F) : (packed & 0x0F);
                    const float4 wv = d1 * (float) Q4K_SC(blk1, sub) * convert_float4(value) -
                                      dm1 * (float) Q4K_MN(blk1, sub);
                    s10 += dot(wv, x0);
                    s11 += dot(wv, x1);
                    s12 += dot(wv, x2);
                    s13 += dot(wv, x3);
                }
                if (v2) {
                    const int4 packed = convert_int4(vload4(0, blk2 + 16 + pair * 32 + within));
                    const int4 value = side ? ((packed >> 4) & 0x0F) : (packed & 0x0F);
                    const float4 wv = d2 * (float) Q4K_SC(blk2, sub) * convert_float4(value) -
                                      dm2 * (float) Q4K_MN(blk2, sub);
                    s20 += dot(wv, x0);
                    s21 += dot(wv, x1);
                    s22 += dot(wv, x2);
                    s23 += dot(wv, x3);
                }
                if (v3) {
                    const int4 packed = convert_int4(vload4(0, blk3 + 16 + pair * 32 + within));
                    const int4 value = side ? ((packed >> 4) & 0x0F) : (packed & 0x0F);
                    const float4 wv = d3 * (float) Q4K_SC(blk3, sub) * convert_float4(value) -
                                      dm3 * (float) Q4K_MN(blk3, sub);
                    s30 += dot(wv, x0);
                    s31 += dot(wv, x1);
                    s32 += dot(wv, x2);
                    s33 += dot(wv, x3);
                }
            }
        }
    }
    if (v0) {
        const float t0 = sub_group_reduce_add(s00);
        const float t1 = sub_group_reduce_add(s01);
        const float t2 = sub_group_reduce_add(s02);
        const float t3 = sub_group_reduce_add(s03);
        if (lane == 0) {
            out[(size_t) (out_offset + 0) * rows + row0 + 0] = t0;
            out[(size_t) (out_offset + 1) * rows + row0 + 0] = t1;
            out[(size_t) (out_offset + 2) * rows + row0 + 0] = t2;
            out[(size_t) (out_offset + 3) * rows + row0 + 0] = t3;
        }
    }
    if (v1) {
        const float t0 = sub_group_reduce_add(s10);
        const float t1 = sub_group_reduce_add(s11);
        const float t2 = sub_group_reduce_add(s12);
        const float t3 = sub_group_reduce_add(s13);
        if (lane == 0) {
            out[(size_t) (out_offset + 0) * rows + row0 + 1] = t0;
            out[(size_t) (out_offset + 1) * rows + row0 + 1] = t1;
            out[(size_t) (out_offset + 2) * rows + row0 + 1] = t2;
            out[(size_t) (out_offset + 3) * rows + row0 + 1] = t3;
        }
    }
    if (v2) {
        const float t0 = sub_group_reduce_add(s20);
        const float t1 = sub_group_reduce_add(s21);
        const float t2 = sub_group_reduce_add(s22);
        const float t3 = sub_group_reduce_add(s23);
        if (lane == 0) {
            out[(size_t) (out_offset + 0) * rows + row0 + 2] = t0;
            out[(size_t) (out_offset + 1) * rows + row0 + 2] = t1;
            out[(size_t) (out_offset + 2) * rows + row0 + 2] = t2;
            out[(size_t) (out_offset + 3) * rows + row0 + 2] = t3;
        }
    }
    if (v3) {
        const float t0 = sub_group_reduce_add(s30);
        const float t1 = sub_group_reduce_add(s31);
        const float t2 = sub_group_reduce_add(s32);
        const float t3 = sub_group_reduce_add(s33);
        if (lane == 0) {
            out[(size_t) (out_offset + 0) * rows + row0 + 3] = t0;
            out[(size_t) (out_offset + 1) * rows + row0 + 3] = t1;
            out[(size_t) (out_offset + 2) * rows + row0 + 3] = t2;
            out[(size_t) (out_offset + 3) * rows + row0 + 3] = t3;
        }
    }
}

// G2.2r: Q6_K four-token decode with two rows per subgroup. The ql/qh bytes of
// both rows stay in registers across the four sub-blocks, while each activation
// load feeds both rows.
SG8
__kernel void matvec_q6k_decode_sg8_batch_t4_r2(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int rows,
        const int x_offset,
        const int out_offset,
        const int layout) {
    const int gid = (int) get_global_id(0);
    const int group = gid >> 3;
    const int row0 = group * 2;
    if (row0 >= rows) return;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int blocks = cols >> 8;
    const bool v0 = row0 < rows;
    const bool v1 = row0 + 1 < rows;
    float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
    float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const dense_q6 blk0 = dense_q6_at(weights, (size_t)row0 * blocks + b, layout);
        const __global uchar * ql0 = blk0.bits;
        const __global uchar * qh0 = ql0 + 128;
        const __global char * scales0 = blk0.scales;
        const float d0 = blk0.d;
        const dense_q6 blk1 = dense_q6_at(weights, (size_t)(v1 ? row0 + 1 : row0) * blocks + b, layout);
        const __global uchar * ql1 = blk1.bits;
        const __global uchar * qh1 = ql1 + 128;
        const __global char * scales1 = blk1.scales;
        const float d1 = blk1.d;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int4 qhA = convert_int4(vload4(0, qh0 + g * 32 + within));
            const int4 qlA0 = convert_int4(vload4(0, ql0 + (g * 2) * 32 + within));
            const int4 qlB0 = convert_int4(vload4(0, ql0 + (g * 2 + 1) * 32 + within));
            const int4 qhB = convert_int4(vload4(0, qh1 + g * 32 + within));
            const int4 qlA1 = convert_int4(vload4(0, ql1 + (g * 2) * 32 + within));
            const int4 qlB1 = convert_int4(vload4(0, ql1 + (g * 2 + 1) * 32 + within));
            const int offset = b * 256 + g * 128 + within;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int s = g * 4 + t;
                const int scale_index = (within < 16) ? s * 2 : s * 2 + 1;
                const float scale0 = d0 * (float) scales0[scale_index];
                const float scale1 = d1 * (float) scales1[scale_index];
                const int4 ql4_0 = (t & 1) ? qlB0 : qlA0;
                const int4 low0 = (t & 2) ? (ql4_0 >> 4) : (ql4_0 & 0x0F);
                const int4 value0 = (low0 | (((qhA >> (t * 2)) & 0x03) << 4)) - 32;
                const int4 ql4_1 = (t & 1) ? qlB1 : qlA1;
                const int4 low1 = (t & 2) ? (ql4_1 >> 4) : (ql4_1 & 0x0F);
                const int4 value1 = (low1 | (((qhB >> (t * 2)) & 0x03) << 4)) - 32;
                const float4 wv0 = scale0 * convert_float4(value0);
                const float4 wv1 = scale1 * convert_float4(value1);
                const int element = offset + t * 32;
                {
                    const float4 x0 = vload4(0, x + (size_t) (x_offset + 0) * cols + element);
                    const float4 x1 = vload4(0, x + (size_t) (x_offset + 1) * cols + element);
                    const float4 x2 = vload4(0, x + (size_t) (x_offset + 2) * cols + element);
                    const float4 x3 = vload4(0, x + (size_t) (x_offset + 3) * cols + element);
                    s00 += dot(wv0, x0);
                    s01 += dot(wv0, x1);
                    s02 += dot(wv0, x2);
                    s03 += dot(wv0, x3);
                    s10 += dot(wv1, x0);
                    s11 += dot(wv1, x1);
                    s12 += dot(wv1, x2);
                    s13 += dot(wv1, x3);
                }
            }
        }
    }
    if (v0) {
        const float t0 = sub_group_reduce_add(s00);
        const float t1 = sub_group_reduce_add(s01);
        const float t2 = sub_group_reduce_add(s02);
        const float t3 = sub_group_reduce_add(s03);
        if (lane == 0) {
            out[(size_t) (out_offset + 0) * rows + row0 + 0] = t0;
            out[(size_t) (out_offset + 1) * rows + row0 + 0] = t1;
            out[(size_t) (out_offset + 2) * rows + row0 + 0] = t2;
            out[(size_t) (out_offset + 3) * rows + row0 + 0] = t3;
        }
    }
    if (v1) {
        const float t0 = sub_group_reduce_add(s10);
        const float t1 = sub_group_reduce_add(s11);
        const float t2 = sub_group_reduce_add(s12);
        const float t3 = sub_group_reduce_add(s13);
        if (lane == 0) {
            out[(size_t) (out_offset + 0) * rows + row0 + 1] = t0;
            out[(size_t) (out_offset + 1) * rows + row0 + 1] = t1;
            out[(size_t) (out_offset + 2) * rows + row0 + 1] = t2;
            out[(size_t) (out_offset + 3) * rows + row0 + 1] = t3;
        }
    }
}

// Prefill tile of eight tokens and two rows per subgroup. It keeps the same
// sixteen f32 accumulators as t4_r4 but decodes each weight block once per
// eight tokens instead of four, halving weight traffic during prefill. The
// two-row group keeps the subgroup count twice that of t4_r4, so occupancy
// does not drop with the longer token tile.
SG8
__kernel void matvec_q4k_decode_sg8_batch_t8_r2(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int rows,
        const int x_start,
        const int out_start,
        const int layout) {
    const int x_offset = x_start + (int) get_global_id(1) * 8;
    const int out_offset = out_start + (int) get_global_id(1) * 8;
    const int gid = (int) get_global_id(0);
    const int group = gid >> 3;
    const int row0 = group * 2;
    if (row0 >= rows) return;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int blocks = cols >> 8;
    const bool v1 = row0 + 1 < rows;
    const __global uchar * base0 = q4_row(weights, row0 + 0, blocks, layout);
    const __global uchar * base1 = v1 ? q4_row(weights, row0 + 1, blocks, layout) : base0;
    float s0[8];
    float s1[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        s0[t] = 0.0f;
        s1[t] = 0.0f;
    }
    for (int b = 0; b < blocks; ++b) {
        const __global uchar * blk0 = base0 + b * (layout ? 576 : 144);
        const __global uchar * blk1 = base1 + b * (layout ? 576 : 144);
        const float d0 = (float) vload_half(0, (const __global half *) blk0);
        const float dm0 = (float) vload_half(0, (const __global half *) (blk0 + 2));
        const float d1 = (float) vload_half(0, (const __global half *) blk1);
        const float dm1 = (float) vload_half(0, (const __global half *) (blk1 + 2));
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            #pragma unroll
            for (int side = 0; side < 2; ++side) {
                const int sub = pair * 2 + side;
                const int offset = b * 256 + pair * 64 + side * 32 + within;
                const int4 packed0 = convert_int4(vload4(0, blk0 + 16 + pair * 32 + within));
                const int4 value0 = side ? ((packed0 >> 4) & 0x0F) : (packed0 & 0x0F);
                const float4 wv0 = d0 * (float) Q4K_SC(blk0, sub) * convert_float4(value0) -
                                   dm0 * (float) Q4K_MN(blk0, sub);
                const int4 packed1 = convert_int4(vload4(0, blk1 + 16 + pair * 32 + within));
                const int4 value1 = side ? ((packed1 >> 4) & 0x0F) : (packed1 & 0x0F);
                const float4 wv1 = d1 * (float) Q4K_SC(blk1, sub) * convert_float4(value1) -
                                   dm1 * (float) Q4K_MN(blk1, sub);
                #pragma unroll
                for (int token = 0; token < 8; ++token) {
                    const float4 xv =
                        vload4(0, x + (size_t) (x_offset + token) * cols + offset);
                    s0[token] += dot(wv0, xv);
                    s1[token] += dot(wv1, xv);
                }
            }
        }
    }
    #pragma unroll
    for (int token = 0; token < 8; ++token) {
        const float total0 = sub_group_reduce_add(s0[token]);
        const float total1 = sub_group_reduce_add(s1[token]);
        if (lane == 0) {
            out[(size_t) (out_offset + token) * rows + row0] = total0;
            if (v1) out[(size_t) (out_offset + token) * rows + row0 + 1] = total1;
        }
    }
}

// Q6_K equivalent of the eight-token, two-row prefill tile.
SG8
__kernel void matvec_q6k_decode_sg8_batch_t8_r2(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int rows,
        const int x_start,
        const int out_start,
        const int layout) {
    const int x_offset = x_start + (int) get_global_id(1) * 8;
    const int out_offset = out_start + (int) get_global_id(1) * 8;
    const int gid = (int) get_global_id(0);
    const int group = gid >> 3;
    const int row0 = group * 2;
    if (row0 >= rows) return;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int blocks = cols >> 8;
    const bool v1 = row0 + 1 < rows;
    float s0[8];
    float s1[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        s0[t] = 0.0f;
        s1[t] = 0.0f;
    }
    for (int b = 0; b < blocks; ++b) {
        const dense_q6 blk0 = dense_q6_at(weights, (size_t)row0 * blocks + b, layout);
        const __global uchar * ql0 = blk0.bits;
        const __global uchar * qh0 = ql0 + 128;
        const __global char * scales0 = blk0.scales;
        const float d0 = blk0.d;
        const dense_q6 blk1 = dense_q6_at(weights, (size_t)(v1 ? row0 + 1 : row0) * blocks + b, layout);
        const __global uchar * ql1 = blk1.bits;
        const __global uchar * qh1 = ql1 + 128;
        const __global char * scales1 = blk1.scales;
        const float d1 = blk1.d;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int4 qhA = convert_int4(vload4(0, qh0 + g * 32 + within));
            const int4 qlA0 = convert_int4(vload4(0, ql0 + (g * 2) * 32 + within));
            const int4 qlB0 = convert_int4(vload4(0, ql0 + (g * 2 + 1) * 32 + within));
            const int4 qhB = convert_int4(vload4(0, qh1 + g * 32 + within));
            const int4 qlA1 = convert_int4(vload4(0, ql1 + (g * 2) * 32 + within));
            const int4 qlB1 = convert_int4(vload4(0, ql1 + (g * 2 + 1) * 32 + within));
            const int offset = b * 256 + g * 128 + within;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int s = g * 4 + t;
                const int scale_index = (within < 16) ? s * 2 : s * 2 + 1;
                const float scale0 = d0 * (float) scales0[scale_index];
                const float scale1 = d1 * (float) scales1[scale_index];
                const int4 ql4_0 = (t & 1) ? qlB0 : qlA0;
                const int4 low0 = (t & 2) ? (ql4_0 >> 4) : (ql4_0 & 0x0F);
                const int4 value0 = (low0 | (((qhA >> (t * 2)) & 0x03) << 4)) - 32;
                const int4 ql4_1 = (t & 1) ? qlB1 : qlA1;
                const int4 low1 = (t & 2) ? (ql4_1 >> 4) : (ql4_1 & 0x0F);
                const int4 value1 = (low1 | (((qhB >> (t * 2)) & 0x03) << 4)) - 32;
                const float4 wv0 = scale0 * convert_float4(value0);
                const float4 wv1 = scale1 * convert_float4(value1);
                const int element = offset + t * 32;
                #pragma unroll
                for (int token = 0; token < 8; ++token) {
                    const float4 xv =
                        vload4(0, x + (size_t) (x_offset + token) * cols + element);
                    s0[token] += dot(wv0, xv);
                    s1[token] += dot(wv1, xv);
                }
            }
        }
    }
    #pragma unroll
    for (int token = 0; token < 8; ++token) {
        const float total0 = sub_group_reduce_add(s0[token]);
        const float total1 = sub_group_reduce_add(s1[token]);
        if (lane == 0) {
            out[(size_t) (out_offset + token) * rows + row0] = total0;
            if (v1) out[(size_t) (out_offset + token) * rows + row0 + 1] = total1;
        }
    }
}



#endif

#endif






#ifdef cl_khr_subgroups
// G2.4 fused decode kernels for LFM2.5 single-request path.

SG8
__kernel void matvec_qkv_q4k_q6k_decode_sg8(
        __global const uchar * wq,
        __global const uchar * wk,
        __global const uchar * wv,
        __global const float * x,
        __global float * qout,
        __global float * kout,
        __global float * vout,
        const int cols,
        const int q_rows,
        const int kv_rows,
        const int v_is_q6) {
    const int gid = (int) get_global_id(0);
    const int global_row = gid >> 3;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int blocks = cols >> 8;
    if (global_row < q_rows) {
        const __global uchar * base = wq + (size_t) global_row * blocks * 144;
        const float sum = ih_q4k_dot_lane(base, x, cols, within);
        const float total = sub_group_reduce_add(sum);
        if (lane == 0) qout[global_row] = total;
        return;
    }
    int row = global_row - q_rows;
    if (row < kv_rows) {
        const __global uchar * base = wk + (size_t) row * blocks * 144;
        const float sum = ih_q4k_dot_lane(base, x, cols, within);
        const float total = sub_group_reduce_add(sum);
        if (lane == 0) kout[row] = total;
        return;
    }
    row -= kv_rows;
    if (row < kv_rows) {
        float sum;
        if (v_is_q6 != 0) {
            const __global uchar * base = wv + (size_t) row * blocks * 210;
            sum = ih_q6k_dot_lane(base, x, cols, within);
        } else {
            const __global uchar * base = wv + (size_t) row * blocks * 144;
            sum = ih_q4k_dot_lane(base, x, cols, within);
        }
        const float total = sub_group_reduce_add(sum);
        if (lane == 0) vout[row] = total;
    }
}

static void ih_norm_rope_head(__global float * data,
                              __global const float * weight,
                              __global const float * factors,
                              const int head_dim, const int n_rot,
                              const int position, const float freq_base,
                              const float pos_scale, const float epsilon,
                              const int lane) {
    float sumsq = 0.0f;
    for (int i = lane; i < head_dim; i += 8) {
        const float value = data[i];
        sumsq += value * value;
    }
    const float total = sub_group_reduce_add(sumsq);
    const float scale = rsqrt(total / (float) head_dim + epsilon);
    for (int i = lane; i < head_dim; i += 8) {
        data[i] *= scale * weight[i];
    }
    for (int pair = lane; pair < n_rot / 2; pair += 8) {
        const int first = pair;
        const int second = pair + head_dim / 2;
        const float theta = (float) position * pos_scale *
                            pow(freq_base, -2.0f * (float) pair / (float) n_rot) /
                            factors[pair];
        const float cosine = cos(theta);
        const float sine = sin(theta);
        const float a = data[first];
        const float b = data[second];
        data[first] = a * cosine - b * sine;
        data[second] = a * sine + b * cosine;
    }
}

SG8
__kernel void qk_norm_rope_f32(
        __global float * q,
        __global float * k,
        __global const float * q_weight,
        __global const float * k_weight,
        __global const float * factors,
        const int heads,
        const int kv_heads,
        const int head_dim,
        const int n_rot,
        const int position,
        const float freq_base,
        const float pos_scale,
        const float epsilon) {
    const int gid = (int) get_global_id(0);
    const int head = gid >> 3;
    const int lane = gid & 7;
    if (head >= heads && head >= kv_heads) return;
    if (head < heads) {
        ih_norm_rope_head(q + (size_t) head * head_dim, q_weight, factors,
                          head_dim, n_rot, position, freq_base, pos_scale,
                          epsilon, lane);
    }
    if (head < kv_heads) {
        ih_norm_rope_head(k + (size_t) head * head_dim, k_weight, factors,
                          head_dim, n_rot, position, freq_base, pos_scale,
                          epsilon, lane);
    }
}

SG8
__kernel void matvec_q6k_expert_down_sum(
        __global const uchar * weights,
        __global const int * expert_ids,
        __global const float * x,
        __global const float * route_weights,
        __global float * out,
        const int cols,
        const int expert_stride,
        const int slots,
        const int rows) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    if (row >= rows) return;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int blocks = cols >> 8;
    float acc = 0.0f;
    for (int slot = 0; slot < slots; ++slot) {
        const __global uchar * base =
            weights + (size_t) expert_ids[slot] * expert_stride +
            (size_t) row * blocks * 210;
        const float sum = ih_q6k_dot_lane(base, x + (size_t) slot * cols, cols,
                                          within);
        const float total = sub_group_reduce_add(sum);
        acc += route_weights[slot] * total;
    }
    if (lane == 0) out[row] = acc;
}

SG8
__kernel void matvec_q4k_expert_down_sum(
        __global const uchar * weights,
        __global const int * expert_ids,
        __global const float * x,
        __global const float * route_weights,
        __global float * out,
        const int cols,
        const int expert_stride,
        const int slots,
        const int rows) {
    const int gid = (int) get_global_id(0);
    const int row = gid >> 3;
    if (row >= rows) return;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int blocks = cols >> 8;
    float acc = 0.0f;
    for (int slot = 0; slot < slots; ++slot) {
        const __global uchar * base =
            weights + (size_t) expert_ids[slot] * expert_stride +
            (size_t) row * blocks * 144;
        const float sum = ih_q4k_dot_lane(base, x + (size_t) slot * cols, cols,
                                          within);
        const float total = sub_group_reduce_add(sum);
        acc += route_weights[slot] * total;
    }
    if (lane == 0) out[row] = acc;
}

SG8
__kernel void lfm2_shortconv_in_decode_q4k(
        __global const uchar * weights,
        __global const float * x,
        __global const float * taps,
        __global float * state,
        __global float * out,
        const int n_embd,
        const int l_cache) {
    const int gid = (int) get_global_id(0);
    const int channel = gid >> 3;
    if (channel >= n_embd) return;
    const int lane = gid & 7;
    const int within = lane * 4;
    const int blocks = n_embd >> 8;
    const __global uchar * bbase =
        weights + (size_t) channel * blocks * 144;
    const __global uchar * cbase =
        weights + (size_t) (channel + n_embd) * blocks * 144;
    const __global uchar * xbase =
        weights + (size_t) (channel + 2 * n_embd) * blocks * 144;
    const float bsum = ih_q4k_dot_lane(bbase, x, n_embd, within);
    const float csum = ih_q4k_dot_lane(cbase, x, n_embd, within);
    const float xsum = ih_q4k_dot_lane(xbase, x, n_embd, within);
    const float b = sub_group_reduce_add(bsum);
    const float c = sub_group_reduce_add(csum);
    const float xv = sub_group_reduce_add(xsum);
    if (lane == 0) {
        const float bx = b * xv;
        float value = bx * taps[(size_t) channel * l_cache + (l_cache - 1)];
        for (int k = 0; k < l_cache - 1; ++k) {
            value += state[(size_t) k * n_embd + channel] *
                     taps[(size_t) channel * l_cache + k];
        }
        out[channel] = c * value;
        for (int k = 0; k < l_cache - 2; ++k) {
            state[(size_t) k * n_embd + channel] =
                state[(size_t) (k + 1) * n_embd + channel];
        }
        state[(size_t) (l_cache - 2) * n_embd + channel] = bx;
    }
}
#endif

#define Q4K_BATCH_TILE 8

// H4i: vectorised Q4_K t8 tile. The block is decoded once and four elements at
// a time feed the eight token accumulators. The min term is applied to sum(x)
// per token, as in the H4g decode kernel.
#define Q4K_T8_ACC(S, XP)                                                                \
    do {                                                                                 \
        const float4 xv_ = vload4(0, (XP));                                              \
        (S) += scale * dot(vf, xv_) - minv * (xv_.x + xv_.y + xv_.z + xv_.w);            \
    } while (0)

__kernel void matvec_q4k_batch_t8_vec(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int x_offset,
        const int tokens) {
    const int row = (int) get_global_id(0);
    const int tile = (int) get_global_id(1);
    const int rows = (int) get_global_size(0);
    const int t0 = tile * Q4K_BATCH_TILE;
    const int count = min(Q4K_BATCH_TILE, tokens - t0);
    if (count <= 0) {
        return;
    }
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) row * blocks * 144;
    if (count == Q4K_BATCH_TILE) {
        const __global float * x0 = x + (size_t) (x_offset + t0) * cols;
        const __global float * x1 = x0 + cols;
        const __global float * x2 = x1 + cols;
        const __global float * x3 = x2 + cols;
        const __global float * x4 = x3 + cols;
        const __global float * x5 = x4 + cols;
        const __global float * x6 = x5 + cols;
        const __global float * x7 = x6 + cols;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        for (int b = 0; b < blocks; ++b) {
            const __global uchar * blk = base + b * 144;
            const float d = (float) vload_half(0, (const __global half *) blk);
            const float dmin = (float) vload_half(0, (const __global half *) (blk + 2));
            int sc[8];
            int mn[8];
            for (int j = 0; j < 4; ++j) {
                sc[j]     = (int) (blk[4 + j] & 0x3F);
                mn[j]     = (int) (blk[8 + j] & 0x3F);
                sc[j + 4] = (int) ((blk[12 + j] & 0x0F) | ((blk[4 + j] >> 2) & 0x30));
                mn[j + 4] = (int) ((blk[12 + j] >> 4)       | ((blk[8 + j] >> 2) & 0x30));
            }
            const __global uchar * qs = blk + 16;
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                #pragma unroll
                for (int side = 0; side < 2; ++side) {
                    const int sub = pair * 2 + side;
                    const float scale = d * (float) sc[sub];
                    const float minv = dmin * (float) mn[sub];
                    const __global uchar * q = qs + pair * 32;
                    const int offset = b * 256 + pair * 64 + side * 32;
                    #pragma unroll
                    for (int i = 0; i < 32; i += 4) {
                        const int4 packed = convert_int4(vload4(0, q + i));
                        const int4 value = side ? ((packed >> 4) & 0x0F) : (packed & 0x0F);
                        const float4 vf = convert_float4(value);
                        Q4K_T8_ACC(s0, x0 + offset + i);
                        Q4K_T8_ACC(s1, x1 + offset + i);
                        Q4K_T8_ACC(s2, x2 + offset + i);
                        Q4K_T8_ACC(s3, x3 + offset + i);
                        Q4K_T8_ACC(s4, x4 + offset + i);
                        Q4K_T8_ACC(s5, x5 + offset + i);
                        Q4K_T8_ACC(s6, x6 + offset + i);
                        Q4K_T8_ACC(s7, x7 + offset + i);
                    }
                }
            }
        }
        out[(size_t) (t0 + 0) * rows + row] = s0;
        out[(size_t) (t0 + 1) * rows + row] = s1;
        out[(size_t) (t0 + 2) * rows + row] = s2;
        out[(size_t) (t0 + 3) * rows + row] = s3;
        out[(size_t) (t0 + 4) * rows + row] = s4;
        out[(size_t) (t0 + 5) * rows + row] = s5;
        out[(size_t) (t0 + 6) * rows + row] = s6;
        out[(size_t) (t0 + 7) * rows + row] = s7;
        return;
    }
    float sum[Q4K_BATCH_TILE];
    for (int j = 0; j < Q4K_BATCH_TILE; ++j) {
        sum[j] = 0.0f;
    }
    dot_tile_q4k(base, x, x_offset, cols, t0, count, sum);
    for (int j = 0; j < count; ++j) {
        out[(size_t) (t0 + j) * rows + row] = sum[j];
    }
}

// Prefill variant for Q4_K: one work item owns a row and up to 8 tokens, so the
// block scales/min and weights are decoded once per tile.
__kernel void matvec_q4k_batch_t8(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int x_offset,
        const int tokens) {
    const int row = (int) get_global_id(0);
    const int tile = (int) get_global_id(1);
    const int rows = (int) get_global_size(0);
    const int t0 = tile * Q4K_BATCH_TILE;
    const int count = min(Q4K_BATCH_TILE, tokens - t0);
    if (count <= 0) {
        return;
    }
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) row * blocks * 144;
    float sum[Q4K_BATCH_TILE];
    for (int t = 0; t < Q4K_BATCH_TILE; ++t) {
        sum[t] = 0.0f;
    }
    dot_tile_q4k(base, x, x_offset, cols, t0, count, sum);
    for (int t = 0; t < count; ++t) {
        out[(size_t) (t0 + t) * rows + row] = sum[t];
    }
}

#define Q6K_BATCH_TILE 8

// H4h: vectorised version of the t8 prefill tile. The block is decoded once and
// four elements at a time feed eight token accumulators, instead of the scalar
// 256-element loop used by the original t8 kernel.
__kernel void matvec_q6k_batch_t8_vec(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int x_offset,
        const int tokens) {
    const int row = (int) get_global_id(0);
    const int tile = (int) get_global_id(1);
    const int rows = (int) get_global_size(0);
    const int t0 = tile * Q6K_BATCH_TILE;
    const int count = min(Q6K_BATCH_TILE, tokens - t0);
    if (count <= 0) {
        return;
    }
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) row * blocks * 210;
    if (count == Q6K_BATCH_TILE) {
        const __global float * x0 = x + (size_t) (x_offset + t0) * cols;
        const __global float * x1 = x0 + cols;
        const __global float * x2 = x1 + cols;
        const __global float * x3 = x2 + cols;
        const __global float * x4 = x3 + cols;
        const __global float * x5 = x4 + cols;
        const __global float * x6 = x5 + cols;
        const __global float * x7 = x6 + cols;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        for (int b = 0; b < blocks; ++b) {
            const __global uchar * blk = base + b * 210;
            const __global uchar * ql = blk;
            const __global uchar * qh = blk + 128;
            const __global char * scales = (const __global char *) (blk + 192);
            const float d = (float) vload_half(0, (const __global half *) (blk + 208));
            const int offset = b * 256;
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int ql_base = (s >> 2) * 64 + (s & 1) * 32;
                const int qh_base = (s >> 2) * 32;
                const int qh_shift = (s & 3) * 2;
                const float scale0 = d * (float) scales[s * 2];
                const float scale1 = d * (float) scales[s * 2 + 1];
                #pragma unroll
                for (int i = 0; i < 32; i += 4) {
                    const int4 ql4 = convert_int4(vload4(0, ql + ql_base + i));
                    const int4 qh4 = convert_int4(vload4(0, qh + qh_base + i));
                    const int4 low = (s & 2) ? (ql4 >> 4) : (ql4 & 0x0F);
                    const int4 value = (low | (((qh4 >> qh_shift) & 0x03) << 4)) - 32;
                    const float4 vf = convert_float4(value);
                    const float scale = (i < 16) ? scale0 : scale1;
                    const int at = offset + s * 32 + i;
                    s0 += scale * dot(vf, vload4(0, x0 + at));
                    s1 += scale * dot(vf, vload4(0, x1 + at));
                    s2 += scale * dot(vf, vload4(0, x2 + at));
                    s3 += scale * dot(vf, vload4(0, x3 + at));
                    s4 += scale * dot(vf, vload4(0, x4 + at));
                    s5 += scale * dot(vf, vload4(0, x5 + at));
                    s6 += scale * dot(vf, vload4(0, x6 + at));
                    s7 += scale * dot(vf, vload4(0, x7 + at));
                }
            }
        }
        out[(size_t) (t0 + 0) * rows + row] = s0;
        out[(size_t) (t0 + 1) * rows + row] = s1;
        out[(size_t) (t0 + 2) * rows + row] = s2;
        out[(size_t) (t0 + 3) * rows + row] = s3;
        out[(size_t) (t0 + 4) * rows + row] = s4;
        out[(size_t) (t0 + 5) * rows + row] = s5;
        out[(size_t) (t0 + 6) * rows + row] = s6;
        out[(size_t) (t0 + 7) * rows + row] = s7;
        return;
    }
    float sum[Q6K_BATCH_TILE];
    for (int j = 0; j < Q6K_BATCH_TILE; ++j) {
        sum[j] = 0.0f;
    }
    dot_tile_q6k(base, x, x_offset, cols, t0, count, sum);
    for (int j = 0; j < count; ++j) {
        out[(size_t) (t0 + j) * rows + row] = sum[j];
    }
}

// Prefill variant: each work item owns one row and a tile of up to 8 tokens,
// so the Q6_K block is decoded once per tile instead of once per token.
__kernel void matvec_q6k_batch_t8(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int x_offset,
        const int tokens) {
    const int row = (int) get_global_id(0);
    const int tile = (int) get_global_id(1);
    const int rows = (int) get_global_size(0);
    const int t0 = tile * Q6K_BATCH_TILE;
    const int count = min(Q6K_BATCH_TILE, tokens - t0);
    if (count <= 0) {
        return;
    }
    const int blocks = cols >> 8;
    const __global uchar * base = weights + (size_t) row * blocks * 210;
    if (count == Q6K_BATCH_TILE) {
        // Full tile: eight explicit accumulators, no private array indexing.
        const int offset0 = (x_offset + t0) * cols;
        const __global float * x0 = x + (size_t) offset0;
        const __global float * x1 = x0 + cols;
        const __global float * x2 = x1 + cols;
        const __global float * x3 = x2 + cols;
        const __global float * x4 = x3 + cols;
        const __global float * x5 = x4 + cols;
        const __global float * x6 = x5 + cols;
        const __global float * x7 = x6 + cols;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        for (int b = 0; b < blocks; ++b) {
            const __global uchar * blk = base + b * 210;
            const __global uchar * ql = blk;
            const __global uchar * qh = blk + 128;
            const __global char * scales = (const __global char *) (blk + 192);
            const float d = (float) vload_half(0, (const __global half *) (blk + 208));
            const int offset = b * 256;
            for (int e = 0; e < 256; ++e) {
                const int s = e >> 5;
                const int within = e & 31;
                const int group = e >> 4;
                const int ql_index = (s >> 2) * 64 + (s & 1) * 32 + within;
                const int ql_value = (s & 2) ? ((ql[ql_index] >> 4) & 0x0F) : (ql[ql_index] & 0x0F);
                const int qh_index = (s >> 2) * 32 + within;
                const int qh_value = (qh[qh_index] >> ((s & 3) * 2)) & 0x03;
                const int value = (ql_value | (qh_value << 4)) - 32;
                const float weight = d * (float) scales[group] * (float) value;
                const int at = offset + e;
                s0 += weight * x0[at];
                s1 += weight * x1[at];
                s2 += weight * x2[at];
                s3 += weight * x3[at];
                s4 += weight * x4[at];
                s5 += weight * x5[at];
                s6 += weight * x6[at];
                s7 += weight * x7[at];
            }
        }
        out[(size_t) (t0 + 0) * rows + row] = s0;
        out[(size_t) (t0 + 1) * rows + row] = s1;
        out[(size_t) (t0 + 2) * rows + row] = s2;
        out[(size_t) (t0 + 3) * rows + row] = s3;
        out[(size_t) (t0 + 4) * rows + row] = s4;
        out[(size_t) (t0 + 5) * rows + row] = s5;
        out[(size_t) (t0 + 6) * rows + row] = s6;
        out[(size_t) (t0 + 7) * rows + row] = s7;
        return;
    }
    float sum[Q6K_BATCH_TILE];
    for (int j = 0; j < Q6K_BATCH_TILE; ++j) {
        sum[j] = 0.0f;
    }
    dot_tile_q6k(base, x, x_offset, cols, t0, count, sum);
    for (int j = 0; j < count; ++j) {
        out[(size_t) (t0 + j) * rows + row] = sum[j];
    }
}
// Fused row kernels. Q/K/V share the same normalised input and are emitted in
// one dispatch when all three tensors use the same quantisation; gate/up are
// emitted together with SwiGLU applied in the same dispatch. Work item (row,
// tile) keeps the same one-row-per-item layout as the t8 kernels, so the dot
// order per row is unchanged.
#define DEFINE_FUSED_ROW_KERNELS(TAG, DOT, BLOCK_BYTES, BLOCK_SHIFT, TILE)                \
__kernel void matvec_qkv_##TAG##_batch_t8(                                                \
        __global const uchar * wq, __global const uchar * wk, __global const uchar * wv,  \
        __global const float * x,                                                         \
        __global float * outq, __global float * outk, __global float * outv,              \
        const int cols, const int q_rows, const int kv_rows,                              \
        const int x_offset, const int tokens) {                                           \
    const int row = (int) get_global_id(0);                                               \
    const int tile = (int) get_global_id(1);                                              \
    const int first = tile * TILE;                                                        \
    const int count = min(TILE, tokens - first);                                          \
    if (count <= 0) {                                                                     \
        return;                                                                           \
    }                                                                                     \
    const int row_bytes = (cols >> BLOCK_SHIFT) * BLOCK_BYTES;                            \
    float sums[TILE];                                                                     \
    for (int j = 0; j < TILE; ++j) {                                                      \
        sums[j] = 0.0f;                                                                   \
    }                                                                                     \
    if (row < q_rows) {                                                                   \
        DOT(wq + (size_t) row * row_bytes, x, x_offset, cols, first, count, sums);        \
        for (int j = 0; j < count; ++j) {                                                 \
            outq[(size_t) (first + j) * q_rows + row] = sums[j];                          \
        }                                                                                 \
    } else if (row < q_rows + kv_rows) {                                                  \
        const int r = row - q_rows;                                                       \
        DOT(wk + (size_t) r * row_bytes, x, x_offset, cols, first, count, sums);          \
        for (int j = 0; j < count; ++j) {                                                 \
            outk[(size_t) (first + j) * kv_rows + r] = sums[j];                           \
        }                                                                                 \
    } else {                                                                              \
        const int r = row - q_rows - kv_rows;                                             \
        DOT(wv + (size_t) r * row_bytes, x, x_offset, cols, first, count, sums);          \
        for (int j = 0; j < count; ++j) {                                                 \
            outv[(size_t) (first + j) * kv_rows + r] = sums[j];                           \
        }                                                                                 \
    }                                                                                     \
}                                                                                         \
__kernel void matvec_swiglu_##TAG##_batch_t8(                                             \
        __global const uchar * wg, __global const uchar * wu,                             \
        __global const float * x, __global float * out,                                   \
        const int cols, const int rows, const int x_offset, const int tokens) {           \
    const int row = (int) get_global_id(0);                                               \
    const int tile = (int) get_global_id(1);                                              \
    const int first = tile * TILE;                                                        \
    const int count = min(TILE, tokens - first);                                          \
    if (count <= 0) {                                                                     \
        return;                                                                           \
    }                                                                                     \
    const int row_bytes = (cols >> BLOCK_SHIFT) * BLOCK_BYTES;                            \
    float gates[TILE];                                                                    \
    float ups[TILE];                                                                      \
    for (int j = 0; j < TILE; ++j) {                                                      \
        gates[j] = 0.0f;                                                                  \
        ups[j] = 0.0f;                                                                    \
    }                                                                                     \
    DOT(wg + (size_t) row * row_bytes, x, x_offset, cols, first, count, gates);           \
    DOT(wu + (size_t) row * row_bytes, x, x_offset, cols, first, count, ups);             \
    for (int j = 0; j < count; ++j) {                                                     \
        const float gate = gates[j];                                                      \
        out[(size_t) (first + j) * rows + row] =                                          \
            (gate / (1.0f + exp(-gate))) * ups[j];                                        \
    }                                                                                     \
}

DEFINE_FUSED_ROW_KERNELS(q4k, dot_tile_q4k, 144, 8, Q4K_BATCH_TILE)
DEFINE_FUSED_ROW_KERNELS(q6k, dot_tile_q6k, 210, 8, Q6K_BATCH_TILE)
DEFINE_FUSED_ROW_KERNELS(q8_0, dot_tile_q8_0, 34, 5, Q8_0_BATCH_TILE)
DEFINE_FUSED_ROW_KERNELS(q5_0, dot_tile_q5_0, 22, 5, Q5_0_BATCH_TILE)
DEFINE_FUSED_ROW_KERNELS(q5_1, dot_tile_q5_1, 24, 5, Q5_1_BATCH_TILE)
DEFINE_FUSED_ROW_KERNELS(q4_0, dot_tile_q4_0, 18, 5, Q4_0_BATCH_TILE)
DEFINE_FUSED_ROW_KERNELS(q4_1, dot_tile_q4_1, 20, 5, Q4_1_BATCH_TILE)

#undef DEFINE_FUSED_ROW_KERNELS




// H4l: Intel-style MoE expert GEMV, ported from llama.cpp's OpenCL
// mul_mv_q4_K_f32/mul_mv_q6_K_f32 (subgroup 16, N_DST=4 / 2 subgroups).
// The goal is to reproduce the reference accumulation order.
typedef struct {
    half d;
    half dmin;
    uchar scales[12];
    uchar qs[128];
} ih_block_q4_K;

typedef struct {
    uchar ql[128];
    uchar qh[64];
    char scales[16];
    half d;
} ih_block_q6_K;

#ifdef cl_intel_required_subgroup_size
#define IH_SG16 __attribute__((intel_reqd_sub_group_size(16)))
#else
#define IH_SG16
#endif

// The Intel MoE expert kernels need sub-group builtins. Devices without
// cl_khr_subgroups (for example NVIDIA Maxwell) simply do not compile them.
#ifdef cl_khr_subgroups
IH_SG16
__kernel void matvec_q4k_expert_intel(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int expert_offset,
        const int x_offset,
        const int rows) {
    const ushort kmask1 = 0x3f3f;
    const ushort kmask2 = 0x0f0f;
    const ushort kmask3 = 0xc0c0;
    const int lane = (int) get_sub_group_local_id();
    const int ix = lane / 8;
    const int it = lane % 8;
    const int iq = it / 4;
    const int ir = it % 4;
    const int nb = cols / 256;
    const int first_row = (int) get_group_id(0) * 4;
    const int nb01 = nb * 144;
    global ih_block_q4_K * xx =
        (global ih_block_q4_K *) (weights + expert_offset + first_row * nb01);
    global float * y = (global float *) (x + x_offset);
    float yl[16];
    float yh[16];
    float sumf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    global float * y4 = y + ix * 256 + 64 * iq + 8 * ir;
    ushort sc16[4];
    uchar * sc8 = (uchar *) sc16;
    for (int ib = ix; ib < nb; ib += 2) {
        float4 sumy = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int i = 0; i < 8; ++i) {
            yl[i + 0] = y4[i + 0];
            sumy.s0 += yl[i + 0];
            yl[i + 8] = y4[i + 32];
            sumy.s1 += yl[i + 8];
            yh[i + 0] = y4[i + 128];
            sumy.s2 += yh[i + 0];
            yh[i + 8] = y4[i + 160];
            sumy.s3 += yh[i + 8];
        }
        global ushort * sc = (global ushort *) xx[ib].scales + iq;
        global ushort * q1 = (global ushort *) xx[ib].qs + 16 * iq + 4 * ir;
        global const uchar * dh = (global const uchar *) &xx[ib].d;
        for (int row = 0; row < 4; ++row) {
            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
            global ushort * q2 = q1 + 32;
            float4 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
            float4 acc2 = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int i = 0; i < 8; i += 2) {
                acc1.s0 += yl[i + 0] * (q1[i / 2] & 0x000F);
                acc1.s1 += yl[i + 1] * (q1[i / 2] & 0x0F00);
                acc1.s2 += yl[i + 8] * (q1[i / 2] & 0x00F0);
                acc1.s3 += yl[i + 9] * (q1[i / 2] & 0xF000);
                acc2.s0 += yh[i + 0] * (q2[i / 2] & 0x000F);
                acc2.s1 += yh[i + 1] * (q2[i / 2] & 0x0F00);
                acc2.s2 += yh[i + 8] * (q2[i / 2] & 0x00F0);
                acc2.s3 += yh[i + 9] * (q2[i / 2] & 0xF000);
            }
            // vload_half keeps the MoE kernel buildable on devices that accept
            // half storage through the load builtin but do not advertise
            // cl_khr_fp16 (for example NVIDIA Maxwell).
            const float dall = (float) vload_half(0, (const __global half *) dh);
            const float dmin = (float) vload_half(0, (const __global half *) (dh + 2));
            sumf[row] += dall * ((acc1.s0 + 1.0f / 256.0f * acc1.s1) * sc8[0] +
                                 (acc1.s2 + 1.0f / 256.0f * acc1.s3) * sc8[1] * 1.0f / 16.0f +
                                 (acc2.s0 + 1.0f / 256.0f * acc2.s1) * sc8[4] +
                                 (acc2.s2 + 1.0f / 256.0f * acc2.s3) * sc8[5] * 1.0f / 16.0f) -
                         dmin * (sumy.s0 * sc8[2] + sumy.s1 * sc8[3] +
                                 sumy.s2 * sc8[6] + sumy.s3 * sc8[7]);
            q1 += nb01 / 2;
            sc += nb01 / 2;
            dh += nb01;
        }
        y4 += 2 * 256;
    }
    for (int row = 0; row < 4; ++row) {
        const float total = sub_group_reduce_add(sumf[row]);
        if (first_row + row < rows && lane == 0) {
            out[first_row + row] = total;
        }
    }
}

IH_SG16
__kernel void matvec_q6k_expert_intel(
        __global const uchar * weights,
        __global const float * x,
        __global float * out,
        const int cols,
        const int expert_offset,
        const int x_offset,
        const int rows) {
    const uchar kmask1 = 0x03;
    const uchar kmask2 = 0x0C;
    const uchar kmask3 = 0x30;
    const uchar kmask4 = 0xC0;
    const int lane = (int) get_sub_group_local_id();
    const int nb = cols / 256;
    const int row = (int) (2 * get_group_id(0) + get_sub_group_id());
    if (row >= rows) {
        return;
    }
    const int tid = lane;
    const int ip = tid / 8;
    const int il = tid % 8;
    const int l0 = 4 * il;
    const int is = 8 * ip + l0 / 16;
    const int y_offset = 128 * ip + l0;
    const int q_offset_l = 64 * ip + l0;
    const int q_offset_h = 32 * ip + l0;
    global ih_block_q6_K * xx =
        (global ih_block_q6_K *) (weights + expert_offset + row * nb * 210);
    global float * yy = (global float *) (x + x_offset);
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        global uchar * q1 = xx[i].ql + q_offset_l;
        global uchar * q2 = q1 + 256 / 8;
        global uchar * qh = xx[i].qh + q_offset_h;
        global char * sc = xx[i].scales + is;
        global float * y = yy + i * 256 + y_offset;
        const float dall = (float) vload_half(0, (const __global half *) &xx[i].d);
        float4 sums = {0.0f, 0.0f, 0.0f, 0.0f};
        sums.s0 += y[0] * ((float) ((q1[0] & 0xF) | ((qh[0] & kmask1) << 4)) - 32.0f);
        sums.s1 += y[32] * ((float) ((q2[0] & 0xF) | ((qh[0] & kmask2) << 2)) - 32.0f);
        sums.s2 += y[64] * ((float) ((q1[0] >> 4) | ((qh[0] & kmask3) << 0)) - 32.0f);
        sums.s3 += y[96] * ((float) ((q2[0] >> 4) | ((qh[0] & kmask4) >> 2)) - 32.0f);
        sums.s0 += y[1] * ((float) ((q1[1] & 0xF) | ((qh[1] & kmask1) << 4)) - 32.0f);
        sums.s1 += y[33] * ((float) ((q2[1] & 0xF) | ((qh[1] & kmask2) << 2)) - 32.0f);
        sums.s2 += y[65] * ((float) ((q1[1] >> 4) | ((qh[1] & kmask3) << 0)) - 32.0f);
        sums.s3 += y[97] * ((float) ((q2[1] >> 4) | ((qh[1] & kmask4) >> 2)) - 32.0f);
        sums.s0 += y[2] * ((float) ((q1[2] & 0xF) | ((qh[2] & kmask1) << 4)) - 32.0f);
        sums.s1 += y[34] * ((float) ((q2[2] & 0xF) | ((qh[2] & kmask2) << 2)) - 32.0f);
        sums.s2 += y[66] * ((float) ((q1[2] >> 4) | ((qh[2] & kmask3) << 0)) - 32.0f);
        sums.s3 += y[98] * ((float) ((q2[2] >> 4) | ((qh[2] & kmask4) >> 2)) - 32.0f);
        sums.s0 += y[3] * ((float) ((q1[3] & 0xF) | ((qh[3] & kmask1) << 4)) - 32.0f);
        sums.s1 += y[35] * ((float) ((q2[3] & 0xF) | ((qh[3] & kmask2) << 2)) - 32.0f);
        sums.s2 += y[67] * ((float) ((q1[3] >> 4) | ((qh[3] & kmask3) << 0)) - 32.0f);
        sums.s3 += y[99] * ((float) ((q2[3] >> 4) | ((qh[3] & kmask4) >> 2)) - 32.0f);
        sumf += dall * (sums.s0 * sc[0] + sums.s1 * sc[2] + sums.s2 * sc[4] + sums.s3 * sc[6]);
    }
    const float total = sub_group_reduce_add(sumf);
    if (lane == 0) {
        out[row] = total;
    }
}
#endif // cl_khr_subgroups

#endif // ENABLE_FP16

__kernel void rope_f32_batch(
        __global float * x,
        __global const float * factors,
        const int start_pos,
        const int heads,
        const int head_dim,
        const int n_rot,
        const float freq_base,
        const float pos_scale) {
    const int pair = (int) get_global_id(0);
    const int head = (int) get_global_id(1);
    const int t = (int) get_global_id(2);
    if (head >= heads || pair >= n_rot / 2) {
        return;
    }
    const float position = (float) (start_pos + t) * pos_scale;
    const float exponent = -2.0f * (float) pair / (float) n_rot;
    const float theta = position * pow(freq_base, exponent) / factors[pair];
    const float c = cos(theta);
    const float s = sin(theta);
    const int base = t * heads * head_dim + head * head_dim + 2 * pair;
    const float x0 = x[base];
    const float x1 = x[base + 1];
    x[base] = x0 * c - x1 * s;
    x[base + 1] = x0 * s + x1 * c;
}

__kernel void rope_f32_batch_neox(
        __global float * x,
        __global const float * factors,
        const int start_pos,
        const int heads,
        const int head_dim,
        const int n_rot,
        const float freq_base,
        const float pos_scale) {
    const int pair = (int) get_global_id(0);
    const int head = (int) get_global_id(1);
    const int t = (int) get_global_id(2);
    if (head >= heads || pair >= n_rot / 2) {
        return;
    }
    const float position = (float) (start_pos + t) * pos_scale;
    const float exponent = -2.0f * (float) pair / (float) n_rot;
    const float theta = position * pow(freq_base, exponent) / factors[pair];
    const float c = cos(theta);
    const float s = sin(theta);
    const int base = t * heads * head_dim + head * head_dim;
    const int half_dim = head_dim / 2;
    const float x0 = x[base + pair];
    const float x1 = x[base + half_dim + pair];
    x[base + pair] = x0 * c - x1 * s;
    x[base + half_dim + pair] = x0 * s + x1 * c;
}

inline float kv_dequant_quant(__global const uchar * base, int index, int kv_type);

// Paged KV mapping. block_size == 0 means a linear/ring cache.
inline int kv_slot(int position, int capacity,
                   __global const int * block_table, int block_size) {
    if (block_size > 0) {
        const int logical = position / block_size;
        const int physical = block_table[logical];
        if (physical < 0) return -1;
        return physical * block_size + position % block_size;
    }
    return position % capacity;
}

inline int kv_retained(int position, int absolute, int block_size, int sinks,
                       int recent) {
    if (block_size <= 0 || recent <= 0) return 1;
    const int sink_blocks = (sinks + block_size - 1) / block_size;
    if (position < sink_blocks * block_size) return 1;
    const int recent_blocks =
        ((sinks + recent + block_size - 1) / block_size) + 1 - sink_blocks;
    const int current_block = absolute / block_size;
    const int first_recent = max(sink_blocks, current_block - recent_blocks + 1);
    return position >= first_recent * block_size;
}

inline float kv_load_f32(__global const float * cache, int position, int n_kv,
                         int head_dim, int kv_head, int dim, int capacity,
                         __global const int * block_table, int block_size) {
    const int slot = kv_slot(position, capacity, block_table, block_size);
    return slot < 0 ? 0.0f
                    : cache[slot * n_kv * head_dim + kv_head * head_dim + dim];
}

#ifdef ENABLE_FP16
inline float kv_load_f16(__global const half * cache, int position, int n_kv,
                         int head_dim, int kv_head, int dim, int capacity,
                         __global const int * block_table, int block_size) {
    const int slot = kv_slot(position, capacity, block_table, block_size);
    return slot < 0 ? 0.0f
                    : (float) cache[slot * n_kv * head_dim + kv_head * head_dim + dim];
}
#endif

inline float kv_load_quant(__global const uchar * cache, int position, int n_kv,
                           int head_dim, int kv_head, int dim, int capacity,
                           __global const int * block_table, int block_size,
                           int kv_type) {
    const int slot = kv_slot(position, capacity, block_table, block_size);
    if (slot < 0) return 0.0f;
    return kv_dequant_quant(cache, slot * n_kv * head_dim + kv_head * head_dim + dim,
                            kv_type);
}

__kernel void kv_write_pair_f32(
        __global const float * keys, __global const float * values,
        __global float * key_cache, __global float * value_cache,
        const int start_pos, const int kv_dim, const int kv_capacity, __global const int * block_table, const int block_size, const int kv_sinks, const int kv_recent) {
    const int t = (int) get_global_id(1);
    const int i = (int) get_global_id(0);
    const int slot = kv_slot(start_pos + t, kv_capacity, block_table, block_size);
    if (slot < 0) return;
    const size_t dest = (size_t) slot * kv_dim + i;
    key_cache[dest] = keys[(size_t) t * kv_dim + i];
    value_cache[dest] = values[(size_t) t * kv_dim + i];
}

__kernel void kv_write_f32(
        __global const float * src,
        __global float * dst,
        const int start_pos,
        const int kv_dim, const int kv_capacity, __global const int * block_table, const int block_size, const int kv_sinks, const int kv_recent) {
    const int t = (int) get_global_id(0);
    const int i = (int) get_global_id(1);
    if (i < kv_dim) {
        const int slot = kv_slot(start_pos + t, kv_capacity, block_table, block_size);
        if (slot >= 0) {
            dst[(size_t) slot * kv_dim + i] = src[(size_t) t * kv_dim + i];
        }
    }
}

__kernel void attention_scores_f32(
        __global const float * q,
        __global const float * k_cache,
        __global float * scores,
        const int start_pos,
        const int n_heads,
        const int n_kv,
        const int head_dim,
        const float scale,
        const int sliding_window, const int kv_capacity, __global const int * block_table, const int block_size, const int kv_sinks, const int kv_recent) {
    const int t = (int) get_global_id(0);
    const int h = (int) get_global_id(1);
    const int s = (int) get_global_id(2);
    const int sequence = (int) get_global_size(2);
    const int group = n_heads / n_kv;
    const int kv_head = h / group;
    const int q_base = t * n_heads * head_dim + h * head_dim;
    const int slot = kv_slot(s, kv_capacity, block_table, block_size);
    const int k_base = slot * n_kv * head_dim + kv_head * head_dim;
    const int absolute = start_pos + t;
    const int first = (block_size > 0 || sliding_window <= 0)
                          ? 0
                          : max(0, absolute - sliding_window + 1);
    float sum = 0.0f;
    if (s >= first && s <= absolute && slot >= 0 &&
        kv_retained(s, absolute, block_size, kv_sinks, kv_recent)) {
        for (int d = 0; d < head_dim; ++d) {
            sum += q[q_base + d] * k_cache[k_base + d];
        }
    }
    scores[(t * n_heads + h) * sequence + s] =
        (s < first || s > absolute || slot < 0 ||
         !kv_retained(s, absolute, block_size, kv_sinks, kv_recent)) ? -1.0e30f : sum * scale;
}

__kernel void softmax_f32(
        __global float * scores,
        const int sequence) {
    const int t = (int) get_global_id(0);
    const int h = (int) get_global_id(1);
    __global float * row = scores + (t * get_global_size(1) + h) * sequence;
    float maximum = row[0];
    for (int s = 1; s < sequence; ++s) {
        maximum = fmax(maximum, row[s]);
    }
    float total = 0.0f;
    for (int s = 0; s < sequence; ++s) {
        row[s] = exp(row[s] - maximum);
        total += row[s];
    }
    const float inverse = 1.0f / total;
    for (int s = 0; s < sequence; ++s) {
        row[s] *= inverse;
    }
}

__kernel void attention_out_f32(
        __global const float * probs,
        __global const float * v_cache,
        __global float * out,
        const int sequence,
        const int n_heads,
        const int n_kv,
        const int head_dim, const int kv_capacity, __global const int * block_table, const int block_size, const int kv_sinks, const int kv_recent) {
    const int d = (int) get_global_id(0);
    const int h = (int) get_global_id(1);
    const int t = (int) get_global_id(2);
    const int group = n_heads / n_kv;
    const int kv_head = h / group;
    float sum = 0.0f;
    for (int s = 0; s < sequence; ++s) {
        const float probability = probs[(t * n_heads + h) * sequence + s];
        if (probability != 0.0f) {
            sum += probability *
                   kv_load_f32(v_cache, s, n_kv, head_dim, kv_head, d, kv_capacity, block_table, block_size);
        }
    }
    out[t * n_heads * head_dim + h * head_dim + d] = sum;
}

#define ATTN_MAX_SEQ 128
#define ATTN_MAX_WG 128

// Fused causal attention for short sequences: one workgroup per (token, head)
// computes the scores, applies the causal mask, does softmax and the weighted
// sum over V. Replaces attention_scores + softmax + attention_out with one
// dispatch. Only used when sequence <= ATTN_MAX_SEQ and the local size equals
// head_dim (64 or 128 in the supported models); otherwise the caller falls
// back to the three separate kernels.
__kernel void attention_fused_f32(
        __global const float * q,
        __global const float * k_cache,
        __global const float * v_cache,
        __global float * out,
        const int start_pos,
        const int n_heads,
        const int n_kv,
        const int head_dim,
        const float scale,
        const int sequence,
        const int sliding_window, const int kv_capacity, __global const int * block_table, const int block_size, const int kv_sinks, const int kv_recent) {
    const int t = (int) get_group_id(0);
    const int h = (int) get_global_id(1);
    const int lid = (int) get_local_id(0);
    const int lsize = (int) get_local_size(0);
    const int group = n_heads / n_kv;
    const int kv_head = h / group;
    const int q_base = t * n_heads * head_dim + h * head_dim;
    const int absolute = start_pos + t;
    const int first = (block_size > 0 || sliding_window <= 0)
                          ? 0
                          : max(0, absolute - sliding_window + 1);
    __local float scores[ATTN_MAX_SEQ];
    __local float scratch[ATTN_MAX_WG];

    for (int s = lid; s < sequence; s += lsize) {
        const int slot = kv_slot(s, kv_capacity, block_table, block_size);
    const int k_base = slot * n_kv * head_dim + kv_head * head_dim;
        float sum = 0.0f;
        if (s >= first && s <= absolute && slot >= 0 &&
        kv_retained(s, absolute, block_size, kv_sinks, kv_recent)) {
            for (int d = 0; d < head_dim; ++d) {
                sum += q[q_base + d] * k_cache[k_base + d];
            }
        }
        scores[s] = (s < first || s > absolute || slot < 0 ||
         !kv_retained(s, absolute, block_size, kv_sinks, kv_recent)) ? -1.0e30f : sum * scale;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float local_max = -1.0e30f;
    for (int s = lid; s < sequence; s += lsize) {
        local_max = fmax(local_max, scores[s]);
    }
    scratch[lid] = local_max;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = lsize / 2; stride > 0; stride >>= 1) {
        if (lid < stride) {
            scratch[lid] = fmax(scratch[lid], scratch[lid + stride]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float maximum = scratch[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    float local_sum = 0.0f;
    for (int s = lid; s < sequence; s += lsize) {
        const float value = exp(scores[s] - maximum);
        scores[s] = value;
        local_sum += value;
    }
    scratch[lid] = local_sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = lsize / 2; stride > 0; stride >>= 1) {
        if (lid < stride) {
            scratch[lid] += scratch[lid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inverse = 1.0f / scratch[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid < head_dim) {
        float sum = 0.0f;
        for (int s = 0; s < sequence; ++s) {
            const float probability = scores[s] * inverse;
            if (probability != 0.0f) {
                sum += probability *
                       kv_load_f32(v_cache, s, n_kv, head_dim, kv_head, lid, kv_capacity, block_table, block_size);
            }
        }
        out[t * n_heads * head_dim + h * head_dim + lid] = sum;
    }
}

#ifdef ENABLE_FP16
__kernel void kv_write_pair_f16(
        __global const float * keys, __global const float * values,
        __global half * key_cache, __global half * value_cache,
        const int start_pos, const int kv_dim, const int kv_capacity, __global const int * block_table, const int block_size, const int kv_sinks, const int kv_recent) {
    const int t = (int) get_global_id(1);
    const int i = (int) get_global_id(0);
    const int slot = kv_slot(start_pos + t, kv_capacity, block_table, block_size);
    if (slot < 0) return;
    const size_t dest = (size_t) slot * kv_dim + i;
    key_cache[dest] = (half) keys[(size_t) t * kv_dim + i];
    value_cache[dest] = (half) values[(size_t) t * kv_dim + i];
}

__kernel void kv_write_f16(
        __global const float * src,
        __global half * dst,
        const int start_pos,
        const int kv_dim, const int kv_capacity, __global const int * block_table, const int block_size, const int kv_sinks, const int kv_recent) {
    const int t = (int) get_global_id(0);
    const int i = (int) get_global_id(1);
    if (i < kv_dim) {
        const int slot = kv_slot(start_pos + t, kv_capacity, block_table, block_size);
        if (slot >= 0) {
            dst[(size_t) slot * kv_dim + i] = (half) src[(size_t) t * kv_dim + i];
        }
    }
}

__kernel void attention_scores_f16(
        __global const float * q,
        __global const half * k_cache,
        __global float * scores,
        const int start_pos,
        const int n_heads,
        const int n_kv,
        const int head_dim,
        const float scale,
        const int sliding_window, const int kv_capacity, __global const int * block_table, const int block_size, const int kv_sinks, const int kv_recent) {
    const int t = (int) get_global_id(0);
    const int h = (int) get_global_id(1);
    const int s = (int) get_global_id(2);
    const int sequence = (int) get_global_size(2);
    const int group = n_heads / n_kv;
    const int kv_head = h / group;
    const int q_base = t * n_heads * head_dim + h * head_dim;
    const int slot = kv_slot(s, kv_capacity, block_table, block_size);
    const int k_base = slot * n_kv * head_dim + kv_head * head_dim;
    const int absolute = start_pos + t;
    const int first = (block_size > 0 || sliding_window <= 0)
                          ? 0
                          : max(0, absolute - sliding_window + 1);
    float sum = 0.0f;
    if (s >= first && s <= absolute && slot >= 0 &&
        kv_retained(s, absolute, block_size, kv_sinks, kv_recent)) {
        for (int d = 0; d < head_dim; ++d) {
            sum += q[q_base + d] * (float) k_cache[k_base + d];
        }
    }
    scores[(t * n_heads + h) * sequence + s] =
        (s < first || s > absolute || slot < 0 ||
         !kv_retained(s, absolute, block_size, kv_sinks, kv_recent)) ? -1.0e30f : sum * scale;
}

__kernel void attention_out_f16(
        __global const float * probs,
        __global const half * v_cache,
        __global float * out,
        const int sequence,
        const int n_heads,
        const int n_kv,
        const int head_dim, const int kv_capacity, __global const int * block_table, const int block_size, const int kv_sinks, const int kv_recent) {
    const int d = (int) get_global_id(0);
    const int h = (int) get_global_id(1);
    const int t = (int) get_global_id(2);
    const int group = n_heads / n_kv;
    const int kv_head = h / group;
    float sum = 0.0f;
    for (int s = 0; s < sequence; ++s) {
        const float probability = probs[(t * n_heads + h) * sequence + s];
        if (probability != 0.0f) {
            sum += probability *
                   kv_load_f16(v_cache, s, n_kv, head_dim, kv_head, d, kv_capacity, block_table, block_size);
        }
    }
    out[t * n_heads * head_dim + h * head_dim + d] = sum;
}

__kernel void attention_fused_f16(
        __global const float * q,
        __global const half * k_cache,
        __global const half * v_cache,
        __global float * out,
        const int start_pos,
        const int n_heads,
        const int n_kv,
        const int head_dim,
        const float scale,
        const int sequence,
        const int sliding_window, const int kv_capacity, __global const int * block_table, const int block_size, const int kv_sinks, const int kv_recent) {
    const int t = (int) get_group_id(0);
    const int h = (int) get_global_id(1);
    const int lid = (int) get_local_id(0);
    const int lsize = (int) get_local_size(0);
    const int group = n_heads / n_kv;
    const int kv_head = h / group;
    const int q_base = t * n_heads * head_dim + h * head_dim;
    const int absolute = start_pos + t;
    const int first = (block_size > 0 || sliding_window <= 0)
                          ? 0
                          : max(0, absolute - sliding_window + 1);
    __local float scores[ATTN_MAX_SEQ];
    __local float scratch[ATTN_MAX_WG];

    for (int s = lid; s < sequence; s += lsize) {
        const int slot = kv_slot(s, kv_capacity, block_table, block_size);
    const int k_base = slot * n_kv * head_dim + kv_head * head_dim;
        float sum = 0.0f;
        if (s >= first && s <= absolute && slot >= 0 &&
        kv_retained(s, absolute, block_size, kv_sinks, kv_recent)) {
            for (int d = 0; d < head_dim; ++d) {
                sum += q[q_base + d] * (float) k_cache[k_base + d];
            }
        }
        scores[s] = (s < first || s > absolute || slot < 0 ||
         !kv_retained(s, absolute, block_size, kv_sinks, kv_recent)) ? -1.0e30f : sum * scale;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float local_max = -1.0e30f;
    for (int s = lid; s < sequence; s += lsize) {
        local_max = fmax(local_max, scores[s]);
    }
    scratch[lid] = local_max;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = lsize / 2; stride > 0; stride >>= 1) {
        if (lid < stride) {
            scratch[lid] = fmax(scratch[lid], scratch[lid + stride]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float maximum = scratch[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    float local_sum = 0.0f;
    for (int s = lid; s < sequence; s += lsize) {
        const float value = exp(scores[s] - maximum);
        scores[s] = value;
        local_sum += value;
    }
    scratch[lid] = local_sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = lsize / 2; stride > 0; stride >>= 1) {
        if (lid < stride) {
            scratch[lid] += scratch[lid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inverse = 1.0f / scratch[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid < head_dim) {
        float sum = 0.0f;
        for (int s = 0; s < sequence; ++s) {
            const float probability = scores[s] * inverse;
            if (probability != 0.0f) {
                sum += probability *
                       kv_load_f16(v_cache, s, n_kv, head_dim, kv_head, lid, kv_capacity, block_table, block_size);
            }
        }
        out[t * n_heads * head_dim + h * head_dim + lid] = sum;
    }
}
#endif // ENABLE_FP16

// q8_0 / q4_0 KV layout: blocks of 32 values. q8_0 uses a float scale and
// 32 signed bytes (36 B/block); q4_0 uses float minimum + float scale and 16
// packed nibbles (24 B/block). kv_type: 1 = q8_0, 2 = q4_0.
inline float kv_dequant_quant(__global const uchar * base, int index, int kv_type) {
    const int block = index >> 5;
    const int offset = index & 31;
    if (kv_type == 1) {
        __global const uchar * p = base + block * 36;
        const float scale = *(__global const float *) p;
        return scale * (float) ((__global const char *) (p + 4))[offset];
    }
    __global const uchar * p = base + block * 24;
    const float minimum = *(__global const float *) p;
    const float scale = *(__global const float *) (p + 4);
    const uchar packed = p[8 + (offset >> 1)];
    const int nibble = (offset & 1) ? (packed >> 4) : (packed & 0x0F);
    return minimum + (float) nibble * scale;
}

__kernel void kv_write_quant(
        __global const float * src,
        __global uchar * dst,
        const int start_pos,
        const int kv_dim,
        const int kv_type, const int kv_capacity, __global const int * block_table, const int block_size, const int kv_sinks, const int kv_recent) {
    const int t = (int) get_global_id(0);
    const int i = (int) get_global_id(1);
    if (i >= kv_dim) return;
    const int block = i >> 5;
    const int offset = i & 31;
    const int elements = min(32, kv_dim - block * 32);
    const int slot = kv_slot(start_pos + t, kv_capacity, block_table, block_size);
    if (slot < 0) return;
    __global const float * row = src + (size_t) t * kv_dim + block * 32;
    if (kv_type == 1) {
        __global uchar * base =
            dst + ((size_t) slot * (kv_dim / 32) + block) * 36;
        float max_abs = 0.0f;
        for (int j = 0; j < elements; ++j) max_abs = fmax(max_abs, fabs(row[j]));
        const float scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f;
        if (offset == 0) *(__global float *) base = scale;
        int q = (int) rint(row[offset] / scale);
        q = max(-127, min(127, q));
        base[4 + offset] = (uchar) ((char) q);
    } else {
        __global uchar * base =
            dst + ((size_t) slot * (kv_dim / 32) + block) * 24;
        float minimum = row[0];
        float maximum = row[0];
        for (int j = 1; j < elements; ++j) {
            minimum = fmin(minimum, row[j]);
            maximum = fmax(maximum, row[j]);
        }
        const float scale = maximum > minimum ? (maximum - minimum) / 15.0f : 1.0f;
        if (offset == 0) {
            *(__global float *) base = minimum;
            *(__global float *) (base + 4) = scale;
        }
        if ((offset & 1) == 0) {
            int low = (int) rint((row[offset] - minimum) / scale);
            int high = (offset + 1 < elements)
                           ? (int) rint((row[offset + 1] - minimum) / scale)
                           : 0;
            low = max(0, min(15, low));
            high = max(0, min(15, high));
            base[8 + (offset >> 1)] = (uchar) (low | (high << 4));
        }
    }
}

__kernel void attention_scores_quant(
        __global const float * q,
        __global const uchar * k_cache,
        __global float * scores,
        const int start_pos,
        const int n_heads,
        const int n_kv,
        const int head_dim,
        const float scale,
        const int sliding_window,
        const int kv_type, const int kv_capacity, __global const int * block_table, const int block_size, const int kv_sinks, const int kv_recent) {
    const int t = (int) get_global_id(0);
    const int h = (int) get_global_id(1);
    const int s = (int) get_global_id(2);
    const int sequence = (int) get_global_size(2);
    const int group = n_heads / n_kv;
    const int kv_head = h / group;
    const int q_base = t * n_heads * head_dim + h * head_dim;
    const int slot = kv_slot(s, kv_capacity, block_table, block_size);
    const int k_base = slot * n_kv * head_dim + kv_head * head_dim;
    const int absolute = start_pos + t;
    const int first = (block_size > 0 || sliding_window <= 0)
                          ? 0
                          : max(0, absolute - sliding_window + 1);
    float sum = 0.0f;
    if (s >= first && s <= absolute && slot >= 0 &&
        kv_retained(s, absolute, block_size, kv_sinks, kv_recent)) {
        for (int d = 0; d < head_dim; ++d) {
            sum += q[q_base + d] * kv_dequant_quant(k_cache, k_base + d, kv_type);
        }
    }
    scores[(t * n_heads + h) * sequence + s] =
        (s < first || s > absolute || slot < 0 ||
         !kv_retained(s, absolute, block_size, kv_sinks, kv_recent)) ? -1.0e30f : sum * scale;
}

__kernel void attention_out_quant(
        __global const float * probs,
        __global const uchar * v_cache,
        __global float * out,
        const int sequence,
        const int n_heads,
        const int n_kv,
        const int head_dim,
        const int kv_type, const int kv_capacity, __global const int * block_table, const int block_size, const int kv_sinks, const int kv_recent) {
    const int d = (int) get_global_id(0);
    const int h = (int) get_global_id(1);
    const int t = (int) get_global_id(2);
    const int group = n_heads / n_kv;
    const int kv_head = h / group;
    float sum = 0.0f;
    for (int s = 0; s < sequence; ++s) {
        const float probability = probs[(t * n_heads + h) * sequence + s];
        if (probability != 0.0f) {
            sum += probability *
                   kv_load_quant(v_cache, s, n_kv, head_dim, kv_head, d, kv_capacity, block_table, block_size, kv_type);
        }
    }
    out[t * n_heads * head_dim + h * head_dim + d] = sum;
}

__kernel void attention_fused_quant(
        __global const float * q,
        __global const uchar * k_cache,
        __global const uchar * v_cache,
        __global float * out,
        const int start_pos,
        const int n_heads,
        const int n_kv,
        const int head_dim,
        const float scale,
        const int sequence,
        const int sliding_window,
        const int kv_type, const int kv_capacity, __global const int * block_table, const int block_size, const int kv_sinks, const int kv_recent) {
    const int t = (int) get_group_id(0);
    const int h = (int) get_global_id(1);
    const int lid = (int) get_local_id(0);
    const int lsize = (int) get_local_size(0);
    const int group = n_heads / n_kv;
    const int kv_head = h / group;
    const int q_base = t * n_heads * head_dim + h * head_dim;
    const int absolute = start_pos + t;
    const int first = (block_size > 0 || sliding_window <= 0)
                          ? 0
                          : max(0, absolute - sliding_window + 1);
    __local float scores[ATTN_MAX_SEQ];
    __local float scratch[ATTN_MAX_WG];

    for (int s = lid; s < sequence; s += lsize) {
        const int slot = kv_slot(s, kv_capacity, block_table, block_size);
    const int k_base = slot * n_kv * head_dim + kv_head * head_dim;
        float sum = 0.0f;
        if (s >= first && s <= absolute && slot >= 0 &&
        kv_retained(s, absolute, block_size, kv_sinks, kv_recent)) {
            for (int d = 0; d < head_dim; ++d) {
                sum += q[q_base + d] * kv_dequant_quant(k_cache, k_base + d, kv_type);
            }
        }
        scores[s] = (s < first || s > absolute || slot < 0 ||
         !kv_retained(s, absolute, block_size, kv_sinks, kv_recent)) ? -1.0e30f : sum * scale;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float local_max = -1.0e30f;
    for (int s = lid; s < sequence; s += lsize) {
        local_max = fmax(local_max, scores[s]);
    }
    scratch[lid] = local_max;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = lsize / 2; stride > 0; stride >>= 1) {
        if (lid < stride) {
            scratch[lid] = fmax(scratch[lid], scratch[lid + stride]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float maximum = scratch[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    float local_sum = 0.0f;
    for (int s = lid; s < sequence; s += lsize) {
        const float value = exp(scores[s] - maximum);
        scores[s] = value;
        local_sum += value;
    }
    scratch[lid] = local_sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = lsize / 2; stride > 0; stride >>= 1) {
        if (lid < stride) {
            scratch[lid] += scratch[lid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inverse = 1.0f / scratch[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid < head_dim) {
        float sum = 0.0f;
        for (int s = 0; s < sequence; ++s) {
            const float probability = scores[s] * inverse;
            if (probability != 0.0f) {
                sum += probability *
                       kv_load_quant(v_cache, s, n_kv, head_dim, kv_head, lid, kv_capacity, block_table, block_size, kv_type);
            }
        }
        out[t * n_heads * head_dim + h * head_dim + lid] = sum;
    }
}

#define FLASH_MAX_DIM 512

// Flash Attention with online softmax. One workgroup per (token, head); each
// lane owns one output dimension and the workgroup reduces the Q·K dot.
// Storage positions are modulo kv_capacity so SWA ring buffers work.
__kernel void attention_flash_f32(
        __global const float * q,
        __global const float * k_cache,
        __global const float * v_cache,
        __global float * out,
        const int start_pos,
        const int n_heads,
        const int n_kv,
        const int head_dim,
        const float scale,
        const int sliding_window,
        const int kv_capacity, __global const int * block_table, const int block_size, const int kv_sinks, const int kv_recent) {
    const int t = (int) get_group_id(0);
    const int h = (int) get_global_id(1);
    const int lid = (int) get_local_id(0);
    const int lsize = (int) get_local_size(0);
    const int group = n_heads / n_kv;
    const int kv_head = h / group;
    const int q_base = t * n_heads * head_dim + h * head_dim;
    const int absolute = start_pos + t;
    const int first = (block_size > 0 || sliding_window <= 0)
                          ? 0
                          : max(0, absolute - sliding_window + 1);
    __local float red[FLASH_MAX_DIM];
    float maximum = -1.0e30f;
    float total = 0.0f;
    float accumulator = 0.0f;
    int range_start[2];
    int range_end[2];
    int range_count = 0;
    if (block_size > 0 && kv_recent > 0) {
        const int sink_blocks = (kv_sinks + block_size - 1) / block_size;
        if (sink_blocks > 0) {
            range_start[range_count] = 0;
            range_end[range_count] = min(absolute, sink_blocks * block_size - 1);
            ++range_count;
        }
        const int recent_blocks =
            ((kv_sinks + kv_recent + block_size - 1) / block_size) + 1 - sink_blocks;
        const int current_block = absolute / block_size;
        const int recent_start =
            max(sink_blocks, current_block - recent_blocks + 1) * block_size;
        if (recent_start <= absolute) {
            range_start[range_count] = recent_start;
            range_end[range_count] = absolute;
            ++range_count;
        }
    } else {
        range_start[0] = first;
        range_end[0] = absolute;
        range_count = 1;
    }
    for (int range = 0; range < range_count; ++range)
    for (int s = range_start[range]; s <= range_end[range]; ++s) {
        const int storage = kv_slot(s, kv_capacity, block_table, block_size);
        if (storage < 0) continue;
        const int base = storage * n_kv * head_dim + kv_head * head_dim;
        red[lid] = q[q_base + lid] * k_cache[base + lid];
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int stride = lsize / 2; stride > 0; stride >>= 1) {
            if (lid < stride) red[lid] += red[lid + stride];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        const float score = red[0] * scale;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float next_maximum = fmax(maximum, score);
        const float alpha = exp(maximum - next_maximum);
        const float probability = exp(score - next_maximum);
        total = total * alpha + probability;
        accumulator = accumulator * alpha + probability * v_cache[base + lid];
        maximum = next_maximum;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    out[t * n_heads * head_dim + h * head_dim + lid] =
        total > 0.0f ? accumulator / total : 0.0f;
}

#ifdef IH_SMOLLM3_INTEL
// Linear F32 cache, 128 channels. A lane owns the same channel in each
// of the four 32-wide slices. Reduce in the same order as the general SG32
// path so switching tiles never changes the order of the online softmax.
static float4 head128_load(__global const float * head) {
    const int lane = get_sub_group_local_id();
    return (float4)(head[lane], head[lane + 32], head[lane + 64], head[lane + 96]);
}

static float head128_dot(float4 query, float4 key) {
    float result = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) result += sub_group_reduce_add(query[j] * key[j]);
    return result;
}

// Prefill has enough independent (token, head) pairs for one subgroup per
// pair. All four outputs and the softmax state stay in registers.
SG32
__kernel void attention_prefill_f32_128(
        __global const float * q, __global const float * keys,
        __global const float * values, __global float * out,
        const int start, const int heads, const int kv_heads, const float scale) {
    const int t = get_group_id(0);
    const int h = get_global_id(1);
    const int kv = h / (heads / kv_heads);
    const int offset = (t * heads + h) * 128;
    const float4 query = head128_load(q + offset);
    float maximum = -1.0e30f;
    float total = 0.0f;
    float4 acc = 0.0f;
    #pragma unroll 2
    for (int s = 0; s <= start + t; ++s) {
        const int index = (s * kv_heads + kv) * 128;
        const float score = head128_dot(query, head128_load(keys + index)) * scale;
        const float next = fmax(maximum, score);
        const float alpha = exp(maximum - next);
        const float probability = exp(score - next);
        total = total * alpha + probability;
        acc = acc * alpha + probability * head128_load(values + index);
        maximum = next;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        out[offset + j * 32 + get_sub_group_local_id()] = total > 0.0f ? acc[j] / total : 0.0f;
    }
}

// Decode has only one query per head. Four subgroups compute eight scores
// per barrier. Alternate slots so the next tile cannot overwrite a score
// while another subgroup is still consuming it.
SG32
__kernel void attention_decode_f32_128(
        __global const float * q, __global const float * keys,
        __global const float * values, __global float * out,
        const int start, const int heads, const int kv_heads, const float scale) {
    const int h = get_global_id(1);
    const int kv = h / (heads / kv_heads);
    const int lid = get_local_id(0);
    const int subgroup = get_sub_group_id();
    const float4 query = head128_load(q + h * 128);
    __local float scores[2][8];
    float maximum = -1.0e30f;
    float total = 0.0f;
    float acc = 0.0f;
    int slot = 0;
    for (int s = 0; s <= start; s += 8) {
        #pragma unroll
        for (int i = 0; i < 8; i += 4) {
            const int pos = min(s + i + subgroup, start);
            const float4 key = head128_load(keys + (pos * kv_heads + kv) * 128);
            const float dot = head128_dot(query, key);
            if (get_sub_group_local_id() == 0) scores[slot][i + subgroup] = dot * scale;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (s + i <= start) {
                const int index = ((s + i) * kv_heads + kv) * 128 + lid;
                const float score = scores[slot][i];
                const float next = fmax(maximum, score);
                const float alpha = exp(maximum - next);
                const float probability = exp(score - next);
                total = total * alpha + probability;
                acc = acc * alpha + probability * values[index];
                maximum = next;
            }
        }
        slot ^= 1;
    }
    out[h * 128 + lid] = total > 0.0f ? acc / total : 0.0f;
}
#endif

// Subgroup version: each 32-lane subgroup reduces one key position and the
// workgroup combines the partial dots. Two ping-pong local slots avoid the
// second barrier per position that the generic tree reduction needs.
SG32
__kernel void attention_flash_f32_sg(
        __global const float * q,
        __global const float * k_cache,
        __global const float * v_cache,
        __global float * out,
        const int start_pos,
        const int n_heads,
        const int n_kv,
        const int head_dim,
        const float scale,
        const int sliding_window,
        const int kv_capacity, __global const int * block_table, const int block_size, const int kv_sinks, const int kv_recent) {
    const int t = (int) get_group_id(0);
    const int h = (int) get_global_id(1);
    const int lid = (int) get_local_id(0);
    const int lsize = (int) get_local_size(0);
    const int group = n_heads / n_kv;
    const int kv_head = h / group;
    const int q_base = t * n_heads * head_dim + h * head_dim;
    const int absolute = start_pos + t;
    const int first = (block_size > 0 || sliding_window <= 0)
                          ? 0
                          : max(0, absolute - sliding_window + 1);
    __local float red[2][4];
    float maximum = -1.0e30f;
    float total = 0.0f;
    float accumulator = 0.0f;
    int parity = 0;
    int range_start[2];
    int range_end[2];
    int range_count = 0;
    if (block_size > 0 && kv_recent > 0) {
        const int sink_blocks = (kv_sinks + block_size - 1) / block_size;
        if (sink_blocks > 0) {
            range_start[range_count] = 0;
            range_end[range_count] = min(absolute, sink_blocks * block_size - 1);
            ++range_count;
        }
        const int recent_blocks =
            ((kv_sinks + kv_recent + block_size - 1) / block_size) + 1 - sink_blocks;
        const int current_block = absolute / block_size;
        const int recent_start =
            max(sink_blocks, current_block - recent_blocks + 1) * block_size;
        if (recent_start <= absolute) {
            range_start[range_count] = recent_start;
            range_end[range_count] = absolute;
            ++range_count;
        }
    } else {
        range_start[0] = first;
        range_end[0] = absolute;
        range_count = 1;
    }
    const int subgroup = (int) get_sub_group_id();
    const int sublane = (int) get_sub_group_local_id();
    const int subgroup_count = lsize / 32;
    for (int range = 0; range < range_count; ++range)
    for (int s = range_start[range]; s <= range_end[range]; ++s) {
        const int storage = kv_slot(s, kv_capacity, block_table, block_size);
        if (storage < 0) continue;
        const int base = storage * n_kv * head_dim + kv_head * head_dim;
        const float partial = q[q_base + lid] * k_cache[base + lid];
        const float reduced = sub_group_reduce_add(partial);
        if (sublane == 0) red[parity][subgroup] = reduced;
        barrier(CLK_LOCAL_MEM_FENCE);
        float dot = 0.0f;
        for (int g = 0; g < subgroup_count; ++g) dot += red[parity][g];
        const float score = dot * scale;
        const float next_maximum = fmax(maximum, score);
        const float alpha = exp(maximum - next_maximum);
        const float probability = exp(score - next_maximum);
        total = total * alpha + probability;
        accumulator = accumulator * alpha + probability * v_cache[base + lid];
        maximum = next_maximum;
        parity ^= 1;
    }
    out[t * n_heads * head_dim + h * head_dim + lid] =
        total > 0.0f ? accumulator / total : 0.0f;
}

#ifdef ENABLE_FP16
__kernel void attention_flash_f16(
        __global const float * q,
        __global const half * k_cache,
        __global const half * v_cache,
        __global float * out,
        const int start_pos,
        const int n_heads,
        const int n_kv,
        const int head_dim,
        const float scale,
        const int sliding_window,
        const int kv_capacity, __global const int * block_table, const int block_size, const int kv_sinks, const int kv_recent) {
    const int t = (int) get_group_id(0);
    const int h = (int) get_global_id(1);
    const int lid = (int) get_local_id(0);
    const int lsize = (int) get_local_size(0);
    const int group = n_heads / n_kv;
    const int kv_head = h / group;
    const int q_base = t * n_heads * head_dim + h * head_dim;
    const int absolute = start_pos + t;
    const int first = (block_size > 0 || sliding_window <= 0)
                          ? 0
                          : max(0, absolute - sliding_window + 1);
    __local float red[FLASH_MAX_DIM];
    float maximum = -1.0e30f;
    float total = 0.0f;
    float accumulator = 0.0f;
    int range_start[2];
    int range_end[2];
    int range_count = 0;
    if (block_size > 0 && kv_recent > 0) {
        const int sink_blocks = (kv_sinks + block_size - 1) / block_size;
        if (sink_blocks > 0) {
            range_start[range_count] = 0;
            range_end[range_count] = min(absolute, sink_blocks * block_size - 1);
            ++range_count;
        }
        const int recent_blocks =
            ((kv_sinks + kv_recent + block_size - 1) / block_size) + 1 - sink_blocks;
        const int current_block = absolute / block_size;
        const int recent_start =
            max(sink_blocks, current_block - recent_blocks + 1) * block_size;
        if (recent_start <= absolute) {
            range_start[range_count] = recent_start;
            range_end[range_count] = absolute;
            ++range_count;
        }
    } else {
        range_start[0] = first;
        range_end[0] = absolute;
        range_count = 1;
    }
    for (int range = 0; range < range_count; ++range)
    for (int s = range_start[range]; s <= range_end[range]; ++s) {
        const int storage = kv_slot(s, kv_capacity, block_table, block_size);
        if (storage < 0) continue;
        const int base = storage * n_kv * head_dim + kv_head * head_dim;
        red[lid] = q[q_base + lid] * (float) k_cache[base + lid];
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int stride = lsize / 2; stride > 0; stride >>= 1) {
            if (lid < stride) red[lid] += red[lid + stride];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        const float score = red[0] * scale;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float next_maximum = fmax(maximum, score);
        const float alpha = exp(maximum - next_maximum);
        const float probability = exp(score - next_maximum);
        total = total * alpha + probability;
        accumulator = accumulator * alpha + probability * (float) v_cache[base + lid];
        maximum = next_maximum;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    out[t * n_heads * head_dim + h * head_dim + lid] =
        total > 0.0f ? accumulator / total : 0.0f;
}

SG32
__kernel void attention_flash_f16_sg(
        __global const float * q,
        __global const half * k_cache,
        __global const half * v_cache,
        __global float * out,
        const int start_pos,
        const int n_heads,
        const int n_kv,
        const int head_dim,
        const float scale,
        const int sliding_window,
        const int kv_capacity, __global const int * block_table, const int block_size, const int kv_sinks, const int kv_recent) {
    const int t = (int) get_group_id(0);
    const int h = (int) get_global_id(1);
    const int lid = (int) get_local_id(0);
    const int lsize = (int) get_local_size(0);
    const int group = n_heads / n_kv;
    const int kv_head = h / group;
    const int q_base = t * n_heads * head_dim + h * head_dim;
    const int absolute = start_pos + t;
    const int first = (block_size > 0 || sliding_window <= 0)
                          ? 0
                          : max(0, absolute - sliding_window + 1);
    __local float red[2][4];
    float maximum = -1.0e30f;
    float total = 0.0f;
    float accumulator = 0.0f;
    int parity = 0;
    int range_start[2];
    int range_end[2];
    int range_count = 0;
    if (block_size > 0 && kv_recent > 0) {
        const int sink_blocks = (kv_sinks + block_size - 1) / block_size;
        if (sink_blocks > 0) {
            range_start[range_count] = 0;
            range_end[range_count] = min(absolute, sink_blocks * block_size - 1);
            ++range_count;
        }
        const int recent_blocks =
            ((kv_sinks + kv_recent + block_size - 1) / block_size) + 1 - sink_blocks;
        const int current_block = absolute / block_size;
        const int recent_start =
            max(sink_blocks, current_block - recent_blocks + 1) * block_size;
        if (recent_start <= absolute) {
            range_start[range_count] = recent_start;
            range_end[range_count] = absolute;
            ++range_count;
        }
    } else {
        range_start[0] = first;
        range_end[0] = absolute;
        range_count = 1;
    }
    const int subgroup = (int) get_sub_group_id();
    const int sublane = (int) get_sub_group_local_id();
    const int subgroup_count = lsize / 32;
    for (int range = 0; range < range_count; ++range)
    for (int s = range_start[range]; s <= range_end[range]; ++s) {
        const int storage = kv_slot(s, kv_capacity, block_table, block_size);
        if (storage < 0) continue;
        const int base = storage * n_kv * head_dim + kv_head * head_dim;
        const float partial = q[q_base + lid] * (float) k_cache[base + lid];
        const float reduced = sub_group_reduce_add(partial);
        if (sublane == 0) red[parity][subgroup] = reduced;
        barrier(CLK_LOCAL_MEM_FENCE);
        float dot = 0.0f;
        for (int g = 0; g < subgroup_count; ++g) dot += red[parity][g];
        const float score = dot * scale;
        const float next_maximum = fmax(maximum, score);
        const float alpha = exp(maximum - next_maximum);
        const float probability = exp(score - next_maximum);
        total = total * alpha + probability;
        accumulator = accumulator * alpha + probability * (float) v_cache[base + lid];
        maximum = next_maximum;
        parity ^= 1;
    }
    out[t * n_heads * head_dim + h * head_dim + lid] =
        total > 0.0f ? accumulator / total : 0.0f;
}
#endif // ENABLE_FP16

__kernel void attention_flash_quant(
        __global const float * q,
        __global const uchar * k_cache,
        __global const uchar * v_cache,
        __global float * out,
        const int start_pos,
        const int n_heads,
        const int n_kv,
        const int head_dim,
        const float scale,
        const int sliding_window,
        const int kv_capacity,
        const int kv_type, __global const int * block_table, const int block_size, const int kv_sinks, const int kv_recent) {
    const int t = (int) get_group_id(0);
    const int h = (int) get_global_id(1);
    const int lid = (int) get_local_id(0);
    const int lsize = (int) get_local_size(0);
    const int group = n_heads / n_kv;
    const int kv_head = h / group;
    const int q_base = t * n_heads * head_dim + h * head_dim;
    const int absolute = start_pos + t;
    const int first = (block_size > 0 || sliding_window <= 0)
                          ? 0
                          : max(0, absolute - sliding_window + 1);
    __local float red[FLASH_MAX_DIM];
    float maximum = -1.0e30f;
    float total = 0.0f;
    float accumulator = 0.0f;
    int range_start[2];
    int range_end[2];
    int range_count = 0;
    if (block_size > 0 && kv_recent > 0) {
        const int sink_blocks = (kv_sinks + block_size - 1) / block_size;
        if (sink_blocks > 0) {
            range_start[range_count] = 0;
            range_end[range_count] = min(absolute, sink_blocks * block_size - 1);
            ++range_count;
        }
        const int recent_blocks =
            ((kv_sinks + kv_recent + block_size - 1) / block_size) + 1 - sink_blocks;
        const int current_block = absolute / block_size;
        const int recent_start =
            max(sink_blocks, current_block - recent_blocks + 1) * block_size;
        if (recent_start <= absolute) {
            range_start[range_count] = recent_start;
            range_end[range_count] = absolute;
            ++range_count;
        }
    } else {
        range_start[0] = first;
        range_end[0] = absolute;
        range_count = 1;
    }
    for (int range = 0; range < range_count; ++range)
    for (int s = range_start[range]; s <= range_end[range]; ++s) {
        const int storage = kv_slot(s, kv_capacity, block_table, block_size);
        if (storage < 0) continue;
        const int base = storage * n_kv * head_dim + kv_head * head_dim;
        red[lid] = q[q_base + lid] * kv_dequant_quant(k_cache, base + lid, kv_type);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int stride = lsize / 2; stride > 0; stride >>= 1) {
            if (lid < stride) red[lid] += red[lid + stride];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        const float score = red[0] * scale;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float next_maximum = fmax(maximum, score);
        const float alpha = exp(maximum - next_maximum);
        const float probability = exp(score - next_maximum);
        total = total * alpha + probability;
        accumulator = accumulator * alpha +
                      probability * kv_dequant_quant(v_cache, base + lid, kv_type);
        maximum = next_maximum;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    out[t * n_heads * head_dim + h * head_dim + lid] =
        total > 0.0f ? accumulator / total : 0.0f;
}

SG32
__kernel void attention_flash_quant_sg(
        __global const float * q,
        __global const uchar * k_cache,
        __global const uchar * v_cache,
        __global float * out,
        const int start_pos,
        const int n_heads,
        const int n_kv,
        const int head_dim,
        const float scale,
        const int sliding_window,
        const int kv_capacity,
        const int kv_type, __global const int * block_table, const int block_size, const int kv_sinks, const int kv_recent) {
    const int t = (int) get_group_id(0);
    const int h = (int) get_global_id(1);
    const int lid = (int) get_local_id(0);
    const int lsize = (int) get_local_size(0);
    const int group = n_heads / n_kv;
    const int kv_head = h / group;
    const int q_base = t * n_heads * head_dim + h * head_dim;
    const int absolute = start_pos + t;
    const int first = (block_size > 0 || sliding_window <= 0)
                          ? 0
                          : max(0, absolute - sliding_window + 1);
    __local float red[2][4];
    float maximum = -1.0e30f;
    float total = 0.0f;
    float accumulator = 0.0f;
    int parity = 0;
    int range_start[2];
    int range_end[2];
    int range_count = 0;
    if (block_size > 0 && kv_recent > 0) {
        const int sink_blocks = (kv_sinks + block_size - 1) / block_size;
        if (sink_blocks > 0) {
            range_start[range_count] = 0;
            range_end[range_count] = min(absolute, sink_blocks * block_size - 1);
            ++range_count;
        }
        const int recent_blocks =
            ((kv_sinks + kv_recent + block_size - 1) / block_size) + 1 - sink_blocks;
        const int current_block = absolute / block_size;
        const int recent_start =
            max(sink_blocks, current_block - recent_blocks + 1) * block_size;
        if (recent_start <= absolute) {
            range_start[range_count] = recent_start;
            range_end[range_count] = absolute;
            ++range_count;
        }
    } else {
        range_start[0] = first;
        range_end[0] = absolute;
        range_count = 1;
    }
    const int subgroup = (int) get_sub_group_id();
    const int sublane = (int) get_sub_group_local_id();
    const int subgroup_count = lsize / 32;
    for (int range = 0; range < range_count; ++range)
    for (int s = range_start[range]; s <= range_end[range]; ++s) {
        const int storage = kv_slot(s, kv_capacity, block_table, block_size);
        if (storage < 0) continue;
        const int base = storage * n_kv * head_dim + kv_head * head_dim;
        const float partial =
            q[q_base + lid] *
            kv_load_quant(k_cache, s, n_kv, head_dim, kv_head, lid, kv_capacity,
                          block_table, block_size, kv_type);
        const float reduced = sub_group_reduce_add(partial);
        if (sublane == 0) red[parity][subgroup] = reduced;
        barrier(CLK_LOCAL_MEM_FENCE);
        float dot = 0.0f;
        for (int g = 0; g < subgroup_count; ++g) dot += red[parity][g];
        const float score = dot * scale;
        const float next_maximum = fmax(maximum, score);
        const float alpha = exp(maximum - next_maximum);
        const float probability = exp(score - next_maximum);
        total = total * alpha + probability;
        accumulator =
            accumulator * alpha +
            probability *
                kv_load_quant(v_cache, s, n_kv, head_dim, kv_head, lid,
                              kv_capacity, block_table, block_size, kv_type);
        maximum = next_maximum;
        parity ^= 1;
    }
    out[t * n_heads * head_dim + h * head_dim + lid] =
        total > 0.0f ? accumulator / total : 0.0f;
}

__kernel void silu_mul_f32(
        __global const float * gate,
        __global const float * up,
        __global float * out,
        const int n) {
    const int i = (int) get_global_id(0);
    if (i < n) {
        const float value = gate[i];
        out[i] = (value / (1.0f + exp(-value))) * up[i];
    }
}

__kernel void relu_mul_f32(
        __global const float * gate,
        __global const float * up,
        __global float * out,
        const int n) {
    const int i = (int) get_global_id(0);
    if (i < n) {
        out[i] = max(gate[i], 0.0f) * up[i];
    }
}

// GeGLU with the tanh approximation used by Gemma 3 (gelu_pytorch_tanh).
__kernel void gelu_mul_f32(
        __global const float * gate,
        __global const float * up,
        __global float * out,
        const int n) {
    const int i = (int) get_global_id(0);
    if (i < n) {
        const float value = gate[i];
        const float c = 0.7978845608028654f;
        const float cube = value * value * value;
        const float activated = 0.5f * value * (1.0f + tanh(c * (value + 0.044715f * cube)));
        out[i] = activated * up[i];
    }
}

__kernel void softcap_f32(
        __global float * logits,
        const float cap,
        const int n) {
    const int i = (int) get_global_id(0);
    if (i < n) {
        logits[i] = tanh(logits[i] / cap) * cap;
    }
}

// Mirror Sampler::argmax_row: finite logits only, lowest token on ties,
// token 0 for an entirely invalid row. -1 denotes a lane without a candidate.
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void greedy_candidates(__global const float * logits, int vocab,
                                __global int * candidates) {
    const size_t row = get_global_id(1);
    const int lane = get_local_id(0);
    logits += row * vocab;
    int best = -1;
    float score = -INFINITY;
    for (size_t i = get_global_id(0); i < (size_t)vocab; i += get_global_size(0)) {
        const float value = logits[i];
        if ((as_uint(value) & 0x7fffffffu) < 0x7f800000u && value > score) {
            score = value;
            best = (int)i;
        }
    }
    __local int indices[64];
    __local float scores[64];
    indices[lane] = best;
    scores[lane] = score;
    for (int step = 32; step > 0; step >>= 1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < step) {
            const float other = scores[lane + step];
            const int next = indices[lane + step];
            if (other > score || (other == score && next < best)) {
                score = other;
                best = next;
                scores[lane] = score;
                indices[lane] = best;
            }
        }
    }
    if (lane == 0) candidates[row * get_num_groups(0) + get_group_id(0)] = best;
}

// LFM2 causal depthwise short convolution. bcx holds [token][b|c|x] with
// stride 3*n_embd; taps are [channel][tap] (GGML ne0 = l_cache, contiguous).
// One work item owns a channel and walks the token batch in order, so the
// rolling state stays in registers.
__kernel void lfm2_shortconv(
        __global const float * bcx,
        __global const float * taps,
        __global float * state,
        __global float * out,
        const int tokens,
        const int n_embd,
        const int l_cache) {
    const int i = (int) get_global_id(0);
    if (i >= n_embd) {
        return;
    }
    float prev[16];
    const int taps_per_channel = l_cache;
    if (taps_per_channel > 16) {
        return;
    }
    for (int k = 0; k < taps_per_channel - 1; ++k) {
        prev[k] = state[(size_t) k * n_embd + i];
    }
    const __global float * channel_taps = taps + (size_t) i * taps_per_channel;
    const int stride = 3 * n_embd;
    for (int t = 0; t < tokens; ++t) {
        const size_t base = (size_t) t * stride + i;
        const float b = bcx[base];
        const float c = bcx[base + n_embd];
        const float x = bcx[base + 2 * n_embd];
        const float bx = b * x;
        float value = bx * channel_taps[taps_per_channel - 1];
        for (int k = 0; k < taps_per_channel - 1; ++k) {
            value += prev[k] * channel_taps[k];
        }
        out[(size_t) t * n_embd + i] = c * value;
        for (int k = 0; k < taps_per_channel - 2; ++k) {
            prev[k] = prev[k + 1];
        }
        prev[taps_per_channel - 2] = bx;
    }
    for (int k = 0; k < taps_per_channel - 1; ++k) {
        state[(size_t) k * n_embd + i] = prev[k];
    }
}

__kernel void embedding_f32(
        __global const float * table,
        __global const int * ids,
        __global float * out,
        const int n_embd) {
    const int token = (int) get_global_id(0);
    const int col = (int) get_global_id(1);
    if (col < n_embd) {
        out[(size_t) token * n_embd + col] =
            table[(size_t) ids[token] * n_embd + col];
    }
}

// LFM2-style Mamba-3 MIMO layer step. One workgroup per head, one work item
// per head dimension p. State lives in local memory and advances one token at
// a time; the parameters match the 187M MIMO checkpoint (D=128, P=64, R=4).
#define M3_DSTATE 128
#define M3_HEADDIM 64
#define M3_RANK 4
#define M3_ANGLES 32

__kernel void mamba3_layer(
        __global const float * bcx,
        __global const float * mimo_x,
        __global const float * mimo_z,
        __global const float * mimo_o,
        __global const float * B_bias,
        __global const float * C_bias,
        __global const float * B_norm,
        __global const float * C_norm,
        __global const float * dt_bias,
        __global const float * D,
        __global float * angle_state,
        __global float * ssm_state,
        __global float * kv_state,
        __global float * out,
        const int tokens,
        const int d_inner,
        const int d_in_proj,
        const int nheads,
        const float A_floor,
        const float eps) {
    const int head = (int) get_group_id(0);
    const int p = (int) get_local_id(0);
    if (head >= nheads || p >= M3_HEADDIM) {
        return;
    }
    __local float l_ssm[M3_HEADDIM * M3_DSTATE];
    __local float l_q[M3_RANK * M3_DSTATE];
    __local float l_k[M3_RANK * M3_DSTATE];
    __local float l_b[M3_RANK * M3_DSTATE];
    __local float l_c[M3_RANK * M3_DSTATE];
    __local float l_v[M3_RANK * M3_HEADDIM];
    __local float l_z[M3_RANK * M3_HEADDIM];
    __local float l_kstate[M3_RANK * M3_DSTATE];
    __local float l_vstate[M3_RANK * M3_HEADDIM];
    __local float l_angle[M3_ANGLES];

    for (int n = 0; n < M3_DSTATE; ++n) {
        l_ssm[p * M3_DSTATE + n] =
            ssm_state[(size_t) (head * M3_HEADDIM + p) * M3_DSTATE + n];
    }
    if (p == 0) {
        for (int r = 0; r < M3_RANK; ++r) {
            for (int n = 0; n < M3_DSTATE; ++n) {
                l_kstate[r * M3_DSTATE + n] =
                    kv_state[(size_t) (head * M3_RANK + r) * (M3_DSTATE + M3_HEADDIM) + n];
            }
            for (int q = 0; q < M3_HEADDIM; ++q) {
                l_vstate[r * M3_HEADDIM + q] =
                    kv_state[(size_t) (head * M3_RANK + r) * (M3_DSTATE + M3_HEADDIM) +
                             M3_DSTATE + q];
            }
        }
        for (int i = 0; i < M3_ANGLES; ++i) {
            l_angle[i] = angle_state[head * M3_ANGLES + i];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int z_offset = 0;
    const int x_offset = d_inner;
    const int b_offset = 2 * d_inner;
    const int c_offset = b_offset + M3_RANK * M3_DSTATE;
    const int dt_offset = c_offset + M3_RANK * M3_DSTATE;
    const int dA_offset = dt_offset + nheads;
    const int trap_offset = dA_offset + nheads;
    const int angle_offset = trap_offset + nheads;

    for (int token = 0; token < tokens; ++token) {
        const __global float * row = bcx + (size_t) token * d_in_proj;
        const float dt_raw = row[dt_offset + head] + dt_bias[head];
        const float dt = dt_raw > 20.0f ? dt_raw : log1p(exp(dt_raw));
        float a = -(max(row[dA_offset + head], 0.0f) +
                   1.0f / (1.0f - min(row[dA_offset + head], 0.0f)));
        a = min(a, -A_floor);
        const float alpha = exp(a * dt);
        const float trap = 1.0f / (1.0f + exp(-row[trap_offset + head]));
        const float beta = (1.0f - trap) * dt * alpha;
        const float gamma = trap * dt;

        if (p == 0) {
            for (int i = 0; i < M3_ANGLES; ++i) {
                l_angle[i] += tanh(row[angle_offset + i]) * dt * 3.14159265358979323846f;
            }
            for (int r = 0; r < M3_RANK; ++r) {
                float sb = 0.0f;
                float sc = 0.0f;
                for (int n = 0; n < M3_DSTATE; ++n) {
                    const float bv = row[b_offset + r * M3_DSTATE + n];
                    const float cv = row[c_offset + r * M3_DSTATE + n];
                    sb += bv * bv;
                    sc += cv * cv;
                }
                const float rb = rsqrt(sb / (float) M3_DSTATE + eps);
                const float rc = rsqrt(sc / (float) M3_DSTATE + eps);
                for (int n = 0; n < M3_DSTATE; ++n) {
                    l_b[r * M3_DSTATE + n] =
                        row[b_offset + r * M3_DSTATE + n] * rb * B_norm[n];
                    l_c[r * M3_DSTATE + n] =
                        row[c_offset + r * M3_DSTATE + n] * rc * C_norm[n];
                    l_k[r * M3_DSTATE + n] =
                        l_b[r * M3_DSTATE + n] +
                        B_bias[(size_t) (head * M3_RANK + r) * M3_DSTATE + n];
                    l_q[r * M3_DSTATE + n] =
                        l_c[r * M3_DSTATE + n] +
                        C_bias[(size_t) (head * M3_RANK + r) * M3_DSTATE + n];
                }
            }
            for (int i = 0; i < M3_ANGLES; ++i) {
                const float c = cos(l_angle[i]);
                const float s = sin(l_angle[i]);
                for (int r = 0; r < M3_RANK; ++r) {
                    const int i0 = 2 * i;
                    const int i1 = i0 + 1;
                    const float q0 = l_q[r * M3_DSTATE + i0];
                    const float q1 = l_q[r * M3_DSTATE + i1];
                    l_q[r * M3_DSTATE + i0] = q0 * c - q1 * s;
                    l_q[r * M3_DSTATE + i1] = q0 * s + q1 * c;
                    const float k0 = l_k[r * M3_DSTATE + i0];
                    const float k1 = l_k[r * M3_DSTATE + i1];
                    l_k[r * M3_DSTATE + i0] = k0 * c - k1 * s;
                    l_k[r * M3_DSTATE + i1] = k0 * s + k1 * c;
                }
            }
        }
        for (int r = 0; r < M3_RANK; ++r) {
            const int offset = (head * M3_RANK + r) * M3_HEADDIM + p;
            const float xv = row[x_offset + head * M3_HEADDIM + p];
            const float zv = row[z_offset + head * M3_HEADDIM + p];
            l_v[r * M3_HEADDIM + p] = xv * mimo_x[offset];
            l_z[r * M3_HEADDIM + p] = zv * mimo_z[offset];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int n = 0; n < M3_DSTATE; ++n) {
            float prev = 0.0f;
            float curr = 0.0f;
            for (int r = 0; r < M3_RANK; ++r) {
                prev += l_kstate[r * M3_DSTATE + n] * l_vstate[r * M3_HEADDIM + p];
                curr += l_k[r * M3_DSTATE + n] * l_v[r * M3_HEADDIM + p];
            }
            l_ssm[p * M3_DSTATE + n] =
                alpha * l_ssm[p * M3_DSTATE + n] + beta * prev + gamma * curr;
        }
        float y = 0.0f;
        for (int r = 0; r < M3_RANK; ++r) {
            float sum = 0.0f;
            for (int n = 0; n < M3_DSTATE; ++n) {
                sum += l_ssm[p * M3_DSTATE + n] * l_q[r * M3_DSTATE + n];
            }
            sum += D[head] * l_v[r * M3_HEADDIM + p];
            const float zval = l_z[r * M3_HEADDIM + p];
            sum *= zval / (1.0f + exp(-zval));
            y += sum * mimo_o[(size_t) (head * M3_RANK + r) * M3_HEADDIM + p];
        }
        out[(size_t) token * d_inner + head * M3_HEADDIM + p] = y;
        barrier(CLK_LOCAL_MEM_FENCE);

        if (p == 0) {
            for (int r = 0; r < M3_RANK; ++r) {
                for (int n = 0; n < M3_DSTATE; ++n) {
                    l_kstate[r * M3_DSTATE + n] = l_k[r * M3_DSTATE + n];
                }
                for (int q = 0; q < M3_HEADDIM; ++q) {
                    l_vstate[r * M3_HEADDIM + q] = l_v[r * M3_HEADDIM + q];
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    for (int n = 0; n < M3_DSTATE; ++n) {
        ssm_state[(size_t) (head * M3_HEADDIM + p) * M3_DSTATE + n] =
            l_ssm[p * M3_DSTATE + n];
    }
    if (p == 0) {
        for (int i = 0; i < M3_ANGLES; ++i) {
            angle_state[head * M3_ANGLES + i] = l_angle[i];
        }
        for (int r = 0; r < M3_RANK; ++r) {
            for (int n = 0; n < M3_DSTATE; ++n) {
                kv_state[(size_t) (head * M3_RANK + r) * (M3_DSTATE + M3_HEADDIM) + n] =
                    l_kstate[r * M3_DSTATE + n];
            }
            for (int q = 0; q < M3_HEADDIM; ++q) {
                kv_state[(size_t) (head * M3_RANK + r) * (M3_DSTATE + M3_HEADDIM) +
                         M3_DSTATE + q] = l_vstate[r * M3_HEADDIM + q];
            }
        }
    }
}

__kernel void mamba3_gate_silu(
        __global const float * fc1,
        __global float * out,
        const int total,
        const int ffn) {
    const int index = (int) get_global_id(0);
    if (index < total) {
        const int token = index / ffn;
        const int i = index % ffn;
        const float y = fc1[(size_t) token * 2 * ffn + i];
        const float gate = fc1[(size_t) token * 2 * ffn + ffn + i];
        out[index] = y * gate / (1.0f + exp(-gate));
    }
}

__kernel void greedy_winner(__global const float * logits,
                            __global const int * candidates, int count, int vocab,
                            __global int * token) {
    const size_t row = get_global_id(0);
    logits += row * vocab;
    candidates += row * count;
    int best = -1;
    for (int i = 0; i < count; ++i) {
        const int next = candidates[i];
        if (next >= 0 && (best < 0 || logits[next] > logits[best] ||
            (logits[next] == logits[best] && next < best))) best = next;
    }
    token[row] = max(best, 0);
}

// Copy a contiguous float range between two buffers. Used by the DFlash KV
// injection, where the freshly projected K/V rows are appended to a context
// cache that lives at an arbitrary position.
__kernel void copy_offset_f32(__global const float * src,
                              __global float * dst,
                              const int src_offset,
                              const int dst_offset,
                              const int n) {
    const int i = (int) get_global_id(0);
    if (i < n) dst[dst_offset + i] = src[src_offset + i];
}

// Non-causal grouped-query attention for the DFlash block. Each work-item
// handles one token/head and attends over the injected context followed by the
// whole current block, so mask positions can see each other.
__kernel void dspark_attention_f32(
        __global const float * q,      // [block, heads, head_dim]
        __global const float * k_ctx,  // [ctx, kv_heads, head_dim]
        __global const float * v_ctx,  // [ctx, kv_heads, head_dim]
        __global const float * k_blk,  // [block, kv_heads, head_dim]
        __global const float * v_blk,  // [block, kv_heads, head_dim]
        __global float * out,          // [block, heads, head_dim]
        const int ctx_len,
        const int blk_len,
        const int n_heads,
        const int n_kv,
        const int head_dim,
        const float scale) {
    const int token = (int) get_global_id(0);
    const int head = (int) get_global_id(1);
    if (token >= blk_len || head >= n_heads || head_dim > 128) return;
    const int group = n_heads / n_kv;
    const int kv_head = head / group;
    const __global float * qv = q + ((size_t) token * n_heads + head) * head_dim;
    float acc[128];
    for (int d = 0; d < head_dim; ++d) acc[d] = 0.0f;
    float max_score = -INFINITY;
    float sum = 0.0f;
    const int total = ctx_len + blk_len;
    for (int position = 0; position < total; ++position) {
        const __global float * kv;
        const __global float * vv;
        if (position < ctx_len) {
            kv = k_ctx + ((size_t) position * n_kv + kv_head) * head_dim;
            vv = v_ctx + ((size_t) position * n_kv + kv_head) * head_dim;
        } else {
            const int t = position - ctx_len;
            kv = k_blk + ((size_t) t * n_kv + kv_head) * head_dim;
            vv = v_blk + ((size_t) t * n_kv + kv_head) * head_dim;
        }
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) dot += qv[d] * kv[d];
        const float score = dot * scale;
        if (score > max_score) {
            const float factor = exp(max_score - score);
            sum *= factor;
            for (int d = 0; d < head_dim; ++d) acc[d] *= factor;
            max_score = score;
        }
        const float weight = exp(score - max_score);
        sum += weight;
        for (int d = 0; d < head_dim; ++d) acc[d] += weight * vv[d];
    }
    __global float * ov = out + ((size_t) token * n_heads + head) * head_dim;
    const float inverse = sum > 0.0f ? 1.0f / sum : 0.0f;
    for (int d = 0; d < head_dim; ++d) ov[d] = acc[d] * inverse;
}

// DSpark Markov helpers. The whole chain stays on the device so the host does
// not read the 128k-way bias at every block position.
__kernel void dspark_gather_row_f32(__global const float * src,
                                    __global const int * tokens,
                                    __global float * out,
                                    const int token_index,
                                    const int rank) {
    const int i = (int) get_global_id(0);
    if (i < rank) {
        const int token = tokens[token_index];
        out[i] = src[(size_t) token * rank + i];
    }
}

__kernel void dspark_add_bias_f32(__global float * logits,
                                  __global const float * bias,
                                  const int offset,
                                  const int n) {
    const int i = (int) get_global_id(0);
    if (i < n) logits[offset + i] += bias[i];
}

__kernel void dspark_copy_token(__global const int * token,
                                __global int * previous,
                                __global int * results,
                                const int index) {
    const int value = token[0];
    previous[0] = value;
    results[index] = value;
}

// Single-workgroup argmax over base_logits + bias. It also stores the winner
// as the next Markov token, avoiding candidates + winner + copy launches.
__kernel void dspark_argmax_bias_f32(
        __global const float * logits,
        __global const float * bias,
        const int offset,
        const int vocab,
        __global int * previous,
        __global int * results,
        const int index) {
    __local float best_scores[256];
    __local int best_ids[256];
    const int lid = (int) get_local_id(0);
    const int size = (int) get_local_size(0);
    float best = -INFINITY;
    int best_id = 0;
    for (int v = lid; v < vocab; v += size) {
        const float score = logits[offset + v] + bias[v];
        if (score > best) {
            best = score;
            best_id = v;
        }
    }
    best_scores[lid] = best;
    best_ids[lid] = best_id;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = size / 2; stride > 0; stride >>= 1) {
        if (lid < stride) {
            const float other = best_scores[lid + stride];
            const int other_id = best_ids[lid + stride];
            if (other > best_scores[lid] ||
                (other == best_scores[lid] && other_id < best_ids[lid])) {
                best_scores[lid] = other;
                best_ids[lid] = other_id;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        const int token = best_ids[0];
        previous[0] = token;
        results[index] = token;
    }
}
