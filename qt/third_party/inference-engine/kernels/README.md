# OpenCL kernels (Gen9.5)

`gen9/llama_ops.cl` is the OpenCL C program embedded in `ihengine` and executed
on the UHD 620. It started as the scalar M2/M3 reference and is now the actual
GPU path:

- `rmsnorm_f32`, `add_f32`, `add_rmsnorm_f32`, `add_bias_f32`, `matvec_f32`,
  `rope_f32`, `rope_f32_batch_neox`
- `matvec_q4k_f32`, `matvec_q6k_f32`, `matvec_q8_0_f32`, `matvec_q5_0_f32`,
  `matvec_q5_1_f32`, `matvec_q4_0_f32`, `matvec_q4_1_f32` on real GGUF bytes
- batched and token-tiled matvec for Q4_K/Q6_K/Q8_0/Q5_0/Q5_1/Q4_0/Q4_1
- `embedding_q4k_f32`, `embedding_q6k_f32`, `embedding_q8_0_f32`,
  `embedding_q5_0_f32`, `embedding_q5_1_f32`, `embedding_q4_0_f32`,
  `embedding_q4_1_f32`
- `matvec_qkv_<tipo>_batch_t8` (Q/K/V en un despacho) and
  `matvec_swiglu_<tipo>_batch_t8` (gate/up+SwiGLU) for every type above; the
  model path only uses them when the tensors share a type.
- `add_rmsnorm_f32_wg`: one 128-lane workgroup per row for small `n_embd`.
- `attention_fused_f32`: scores + causal mask + softmax + V in one dispatch
  for `sequence <= 128` and `head_dim` 64/128.
- `rope_f32_batch`, `rope_f32_batch_neox`, `kv_write_f32`,
  `attention_scores_f32`, `softmax_f32`, `attention_out_f32`, `silu_mul_f32`

The C++ backend never falls back to CPU for the OpenCL backend; unsupported
types/shapes return exit 3. The Q8_0 path is what enables small models such as
`SmolLM2-135M` (`n_embd=576`), and `add_rmsnorm_f32` fuses residual+RMSNorm to
cut launches.

Provenance: these kernels were written for this project and validated on
`Intel(R) UHD Graphics 620`, OpenCL 3.0 NEO 23.43.027642. The historical
operator evidence is in `../../workspace/diagnoses/engine-m2/` and
`../../workspace/diagnoses/engine-m3/`; those files are not modified by the C++
migration. The scalar loops are a correctness baseline, not a performance
result: the prototype measured them as slower than CPU.

Before reusing a kernel in the C++ path:

1. compile it per device/configuration and record the build log,
2. query the effective subgroup size instead of assuming 8/16/32,
3. compare against the C++ dequantization/matvec reference on real tensors,
4. test `n=1`, `n=8`, `n=32` and non-multiple shapes,
5. only then add a timeline and measure wall time.
