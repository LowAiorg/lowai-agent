# Xeon E5-2650 v4 + Quadro K2200: CPU vs OpenCL (2026-12-01)

Host nuevo del banco: **Intel Xeon E5-2650 v4** (12C/24T, AVX2, 15 GB RAM) y
**NVIDIA Quadro K2200** (GM107, Maxwell, 4 GB). El motor se compiló con
`RelWithDebInfo` y el mismo árbol de fuentes que `build/ihengine`.

## Driver y límite del hardware

| Pieza | Valor |
|---|---|
| Driver | `nvidia-driver-580` 580.178.04, DKMS para `7.3.6-x64v3-xanmod1` |
| OpenCL | NVIDIA CUDA 3.0 (`OpenCL C 1.2`), `CUDA 13.0.100` |
| `cl_khr_fp16` | **no anunciado** por la K2200 |
| Subgrupos | no anunciados (`decode_sg8` desactivado; se usa `vec4`) |

La K2200 no expone `cl_khr_fp16`, así que el camino cuantizado histórico
quedaba bloqueado con `exit 3`. Sin embargo, el compilador NVIDIA acepta
`vload_half` para **almacenamiento** half aunque no anuncie la extensión.

## Cambio de laboratorio en el motor

- Los kernels cuantizados ya sólo leen escalas con `vload_half`; el kernel MoE
  Intel usa también `vload_half` en vez de acceder al campo `half` directamente.
- Los kernels MoE Intel quedan bajo `#ifdef cl_khr_subgroups`; en una GPU sin
  subgrupos no se compilan y el gate los omite.
- Nueva variable opt-in `IH_OPENCL_HALF_STORAGE=1`: permite compilar con
  `-DENABLE_FP16` cuando el dispositivo no anuncia `cl_khr_fp16`, siempre que
  acepte cargas half. Sin la variable el comportamiento por defecto no cambia
  (en la K2200 sigue bloqueando los modelos cuantizados).

## Validación

| Prueba | Resultado |
|---|---|
| `ihengine_tests` | 188/188 |
| `kernels` SmolLM2 Q8_0 (CUDA) | **29/29**, `max_abs` ≤ 1,2e-4 |
| `kernels` SmolLM2 Q4_K_M (CUDA) | **49/49** (Q4_K/Q5_0/Q6_K/Q8_0), `max_abs` ≤ 4,2e-5 |
| `kernels` stories260K F32 vía PoCL (control) | 19/19 |
| PPL SmolLM2 Q8_0, ctx64/1 chunk | CPU 32,4263 · GPU **32,4262** |
| PPL Llama-3.2-1B Q4_K_M, ctx64/1 chunk | CPU **19,8921** · GPU **19,8921** |
| Greedy 1B, 8 tokens | **8/8 idénticos** a CPU (`Paris. The Eiffel Tower is`) |
| Greedy 1B con `--gpu-greedy` | **8/8 idénticos** |
| Logits Qwen3-0.6B, 3 filas de prompt | CPU vs GPU **max abs 4,20e-5** |
| Greedy Qwen3-0.6B, 4 tokens | **4/4 idénticos** (`! I'm a`) |

Qwen3 destapó un fallo preexistente de la **referencia CPU**: `cpu.cpp` sólo
aplicaba RoPE NeoX a `qwen2`, así que `qwen3` usaba RoPE de pares adyacentes.
En posición 0 ambos coinciden (ángulo 0) y a partir de la posición 1 divergían.
Corregido para `qwen2`, `qwen3` y `olmoe`; con el arreglo, las tres filas de
logits de Qwen3 coinciden con la GPU y la generación es idéntica.

## Rendimiento pareado en el mismo host

Mediana de `ihengine bench`, `pp32/tg8`:

| Modelo | Backend | Prefill tok/s | Decode tok/s | Aceleración |
|---|---|---:|---:|---:|
| SmolLM2-135M Q8_0 | CPU | 9,39 | 2,57 | — |
| SmolLM2-135M Q8_0 | OpenCL K2200 | **207,77** | **23,34** | **22,1× / 9,1×** |
| SmolLM2-135M Q4_K_M | CPU | 7,08 | 2,41 | — |
| SmolLM2-135M Q4_K_M | OpenCL K2200 | **243,86** | **31,32** | **34,5× / 13,0×** |
| Llama-3.2-1B Q4_K_M | CPU | 0,504 | 0,261 | — |
| Llama-3.2-1B Q4_K_M | OpenCL K2200 | **31,85** | **6,30** | **63,3× / 24,1×** |
| Qwen3-0.6B Q4_K_M | CPU | 1,406 | 0,598 | — |
| Qwen3-0.6B Q4_K_M | OpenCL K2200 | **68,22** | **13,30** | **48,5× / 22,3×** |

PPL de 31 tokens puntuados: SmolLM2 pasa de 8,08 s (CPU) a 1,05 s (GPU,
7,7×); el 1B de 190,28 s a 4,75 s (40,0×), con PPL idéntica.

### Densos 3B (2026-12-02)

| Modelo | Prefill tok/s | Decode tok/s | VRAM aprox. |
|---|---:|---:|---:|
| Qwen2.5-3B Q4_K_M | 11,34 | 2,45 | 2,35 GB |
| SmolLM3-3B Q4_K_M | 11,24 | 2,49 | 2,41 GB |
| Hermes-3-Llama-3.2-3B Q4_K_M | 10,88 | 2,44 | 2,52 GB |

Los tres pasan tokenizer 10/10, kernels 38/38 y greedy CPU/GPU/`llama.cpp`
8/8. La CPU float32 de 3B necesita swap en este host (12,34 GB de pesos) y no
se usa como medida de tok/s. Gate completo en
[`workspace/diagnoses/engine-3b-dense-20261202/`](../workspace/diagnoses/engine-3b-dense-20261202/).

### CPU cuantizada para 7B/8B (2026-12-02)

`--backend cpu --cpu-quantized` mantiene Q4_K/Q6_K en RAM y evita la expansión
float32:

| Modelo | Prefill tok/s | Decode tok/s | RSS |
|---|---:|---:|---:|
| Qwen2.5-3B Q4_K_M | 12,98 | 8,09 | 2,07 GB |
| Qwen2.5-7B Q4_K_M | 5,84 | 3,89 | 4,82 GB |
| Llama-3.1-8B Q4_K_M | 5,72 | 3,61 | 5,09 GB |

7B/8B no caben en la K2200 (`OpenCL error -4`); esta es la única ruta para
ejecutarlos en el host. Detalle y gates en
[`CPU_CUANTIZADA_7B_8B_20261202.md`](CPU_CUANTIZADA_7B_8B_20261202.md).

### Q3_K 7B en K2200 (2026-12-03)

| Modelo | Backend | Prefill | Decode | RSS |
|---|---|---:|---:|---:|
| Qwen2.5-7B Q3_K | OpenCL K2200 | 2,92 | 1,43 | 3,80 GB |
| Qwen2.5-7B Q3_K | CPU cuantizada | 5,70 | 0,71 | 3,43 GB |

PPL 13,9479 vs 13,9730 de `llama.cpp` (−0,18 %) sobre el mismo GGUF. El modelo
se re-cuantizó desde Q4_K; la calidad absoluta no es representativa de un Q3_K
desde F16. Detalle en [`Q3_K_7B_GPU_20261203.md`](Q3_K_7B_GPU_20261203.md).

### MoE en K2200 (fallback sin subgrupos, 2026-12-02)

| Modelo | Prefill tok/s | Decode tok/s | RSS |
|---|---:|---:|---:|
| Granite-3.1-3B-A800M Q4_K_M | 14,07 | 7,58 | 2,42 GB |
| OLMoE-1B-7B Q4_K_M | — | — | no cabe (4,2 GB) |

Granite conserva la PPL histórica (`5,22636` frente a `5,226348684` de la UHD
620 con subgrupos), así que el fallback es numéricamente equivalente; el coste
es de velocidad (un work-item por fila). Detalle en
[`MOE_SIN_SUBGRUPOS_20261202.md`](MOE_SIN_SUBGRUPOS_20261202.md).

La CPU es la referencia escalar de un solo hilo; estas aceleraciones no se
comparan con un runtime CPU optimizado. Las cifras son humos pareados del
mismo host, no una campaña térmica de 300 s.

## Reproducir

```bash
cd "inference engine"
IH_OPENCL_HALF_STORAGE=1 ./build/ihengine kernels \
  --model ../workspace/models/SmolLM2-135M-Instruct-Q4_K_M.gguf --repeat 2
IH_OPENCL_HALF_STORAGE=1 ./build/ihengine run \
  --model ../workspace/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
  --prompt "The capital of France is" --backend opencl_gen9 \
  --context 32 --max-new-tokens 8
IH_OPENCL_HALF_STORAGE=1 ./build/ihengine bench \
  --model ../workspace/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
  --prompt "Hello world" --backend opencl_gen9 \
  --context 64 --pp 32 --tg 8 --repeat 3
```

Evidencia JSON en
[`workspace/diagnoses/engine-xeon-k2200-20261201/`](../workspace/diagnoses/engine-xeon-k2200-20261201/)
y en `/home/x/xeon-opencl-results/nvidia-opencl/`.
