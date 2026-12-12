# Motor 3 — modelos pequeños sobre shaders Gen9.5 (HD 620 y similares)

**Estado:** propuesta ejecutable; SmolLM2-135M (Q8_0/Q4_K_M/Q4_0/Q6_K/Q5_1)
y Qwen2.5-3B Q4_K_M ya ejecutan en la UHD 620 con kernels propios. QKV y
SwiGLU están fusionados (E3-4), RMSNorm y atención tienen kernels para
`n_embd` pequeño (E3-5), el pareado CPU/OpenCL está confirmado con 10 bloques
(E3-6) y el gate de kernels se elige por el tipo real de cada tensor (E3-3).
**Ámbito:** `inference engine/` (C++17 + OpenCL C), modelos de ~0,1B a ~3B.
**No es:** una nueva campaña de 7B/8B ni una promoción de tok/s.

## 1. Objetivo

Construir una ruta de inferencia **small-first** que use los shaders de la
UHD 620 (y GPUs Gen9/Gen9.5 similares) con kernels propios, formas genéricas y
pocos lanzamientos. La prioridad es latencia útil y estabilidad en modelos
pequeños, no perseguir modelos grandes que no caben o se throttlean.

Objetivos concretos:

1. Ejecutar `SmolLM2-135M` y familia (0,1B–0,4B) en GPU con Q8_0/Q4_0/Q5_0.
2. Soportar Qwen2.5-3B y Llama 3.2 1B como techo denso de la ruta small.
3. Reducir el coste de lanzamiento y de kernels pequeños, que domina en estos
   modelos.
4. Mantener la referencia CPU y los gates de logits/PPL.

## 2. Por qué modelos pequeños

En el 1B/8B el coste dominante es el matvec y el ancho de banda. En 135M–1B el
trabajo por token es mucho menor y el **overhead de lanzamientos/cola** pesa
más. Ejemplo medido en `SmolLM2-135M Q8_0` (pp2/tg8): 4.104 lanzamientos,
0,343 s de suma de kernels y 0,846 s de span; el hueco es overhead, no cómputo.
La optimización correcta es fusión y menos despachos, no más tiles aislados.

## 3. Estrategia de shaders

- OpenCL C como lenguaje de shaders; kernels propios, sin copiar el scheduler
  de llama.cpp.
- Un work item por fila en GEMV; tiles de tokens para reutilizar pesos en
  prefill (Q8_0/Q4_K/Q6_K).
- Kernels genéricos por bloque de cuantización:
  - Q8_0/Q5_0/Q4_0/Q4_1/Q5_1: bloque 32 (implementados).
  - Q4_K/Q6_K: bloque 256 (implementados).
- Fusión progresiva:
  - `add_rmsnorm_f32` (hecho): residual + norma.
  - QKV en un despacho (hecho para tipos coincidentes; fallback explícito).
  - Gate/Up + SwiGLU en un despacho (hecho para tipos coincidentes).
  - Atención fusionada scores+softmax+out para `sequence <= 128` y
    `head_dim` 64/128 (hecho); Flash Attention para secuencias largas sigue
    pendiente.
  - RMSNorm workgroup por fila para `n_embd` pequeño (hecho).
- Buffers persistentes de pesos, KV f32 y scratch; sin asignaciones por token.
- Vectorización `float4`/`half` y subgrupos solo tras validar en el dispositivo.

## 4. Estado actual (2026-11-29)

| Elemento | Estado |
|---|---|
| Tokenizer `smollm` (BPE GPT-2) | implementado; 10/10 prompts |
| `SmolLM2-135M Q8_0` en CPU/GPU | válido; 10/10 logits, max abs 1,26e-4, KL ~0 |
| `SmolLM2-135M Q4_K_M` en GPU | válido; 10/10 logits, max abs 7,76e-5; Q5_0 real |
| `SmolLM2-135M Q4_0` en GPU | válido; 10/10 logits, max abs 7,63e-5; Q4_0/Q4_1 reales |
| `SmolLM2-135M Q6_K` en GPU | válido; gate 32/32 (Q6_K/Q8_0 reales) |
| `SmolLM2-135M Q5_1` en GPU | válido; gate 32/32, logits CPU/GPU max abs 1,76e-4, PPL 34,2063 = CPU |
| PPL ctx128/2 chunks | Q8 33,6191; Q4_K_M 34,2785; Q4_0 36,0952 (CPU = GPU; fusión idéntica) |
| Kernels por tipo real | Q8_0 27/27; Q4_K_M 42/42; Q4_0 37/37; Q6_K 32/32; Q5_1 32/32; 1B 32/32; Qwen 3B 32/32 |
| E3-5 RMSNorm/atención | RMSNorm workgroup 0,104 → 0,0055 s; atención fusionada −480 lanzamientos; default 131,68/25,61 vs `--no-small-opt` 119,99/17,37; 300 s sostenidos: 541 vs 443 ventanas, 137,69/25,06 vs 128,63/18,68 |
| E3-6 pareado confirmado | 10 bloques: pp 12,865 → 117,014 tok/s (+813,3 %), tg 3,509 → 22,847 (+550,6 %), calidad pass, memoria −70,1 % |
| Fusión add+RMSNorm | implementada; 1B y SmolLM2 siguen correctos |
| Fusión QKV/SwiGLU (E3-4) | hecha; SmolLM2 Q8 pp32 513 → 393 lanzamientos y logits idénticos; `--no-fusion` es el control |
| Bench pp32/tg8 (3 parejas) | Q8 fusión **119,0/17,1** vs control **106,6/15,7** tok/s; +11,6 % pp, +8,7 % tg, −23,4 % lanzamientos |
| ihlab | SmolLM2 `cmp-1ec519b800ef02d2` y Qwen2.5-3B `cmp-706295034da1d215`, ambas 2/2 válidas |
| Calidad en ihlab | `quality engine-perplexity` registra PPL GPU vs CPU del mismo build |
| Pareado SmolLM2 | E3-6 `cmp-42cacdb104144c10`: 10 bloques, pp +813,3 %, tg +550,6 %, calidad pass, `confirmed_improvement`; el 5-bloque `cmp-c874a7054c646d01` queda como histórico |
| Qwen2.5-3B Q4_K_M en GPU | válido; tokenizer 10/10, kernels 32/32, logits CPU/GPU 10/10; PPL 14,7522 vs 16,0146 |
| Qwen3-0.6B / 1.7B Q4_K_M | válido; arquitectura `qwen3` con QK-norm; logits vs NumPy 2/2 (4,2e-5), PPL 64,5682 vs 66,4078; bench 0.6B 12,5/12,8 tok/s (host idle) |
| SmolLM3-3B Q4_K_M | válido; `smollm3` con NoPE cada 4 capas y alias `smaug-bpe`; tokenizer 10/10, kernels 33/33, logits 9,54e-4, PPL 8,7032 vs 8,7865, bench 4,15/3,62 tok/s |
| Optimización OpenCL 2026-11-30 | decode 12,8 tok/s tras las tres optimizaciones; sin `clFinish` por kernel, Q6_K vectorizado y t8 solo en prefill |
| 1B Q4_K/Q6_K | sigue pasando; gate 32/32 |

Evidencia: `workspace/diagnoses/engine-native-smollm2-20261129/`,
`engine-native-qwen25-3b-20261129/`,
`engine-native-e3-fusion-20261129/` y
`engine-native-e3-5-6-20261129/`.

## 5. Hitos

| Hito | Trabajo | Gate |
|---|---|---|
| E3-0 | Tokenizer y arquitectura para pequeños: `smollm`, `llama` (SPM), formas no múltiplas de 256 | `validate` + tokenizer 10/10 |
| E3-1 | Q8_0 completo en GPU (matvec, batch, embedding) — hecho | kernels + logits + PPL |
| E3-2 | Q5_0/Q4_0/Q4_1/Q5_1 en GPU; Q5_1 cerrado con GGUF real de laboratorio | kernels + logits + PPL |
| E3-3 | Formas genéricas y gate por tipo real del tensor — hecho; cada tipo del GGUF tiene su caso | `kernels` sin casos K-quant falsos |
| E3-4 | Fusión QKV y gate/up+SwiGLU — hecho; en tipos mixtos hay fallback explícito | 513→393 lanzamientos, logits idénticos |
| E3-5 | RMSNorm workgroup y atención fusionada para `n_embd` pequeño — hecho; control `--no-small-opt` | kernel aislado + modelo; 3 trazas y 9 benches |
| E3-6 | Campaña pareada small CPU vs GPU — confirmada con 10 bloques | `confirmed_improvement`, PPL/logits y RSS |

## 6. Protocolo

- Modelos: SmolLM2-135M (Q8_0/Q4_0/Q4_K_M/Q6_K/Q5_1), stories260K como smoke,
  Llama 3.2 1B como techo. Nada de 7B/8B en esta ruta.
- La fusión se compara siempre contra el mismo build con `--no-fusion`; el
  control no se reconstruye de memoria ni se compara con una versión anterior.
  Para E3-5 el control es `--no-small-opt` (mantiene QKV/SwiGLU).
- Calidad primero: logits CPU vs GPU, PPL con chunks idénticos, top-1/KL.
- Rendimiento: pp/tg separados, ≥3 repeticiones, cola sin profiling, un job GPU
  a la vez. El bench de humo no se promociona.
- Host de las medidas 2026-11-29: Dell Latitude 3400, la mayoría con la
  ventilación taponada por la mesa. El estado térmico mueve los absolutos ~6 %;
  comparar ratios pareados del mismo run, no tok/s entre sesiones.
- Medir lanzamientos y huecos además de tok/s; en small el objetivo puede ser
  reducir despachos sin cambiar la salida.
- Nada se declara adoptado sin comparación pareada y repetible.

## 7. Fuera de alcance

- 7B/8B, MoE grandes y campañas térmicas de varios minutos.
- KV cuantizada, especulación y servidor multi-sesión antes de abrir una nueva
  línea (E3-5/E3-6 ya están cerrados).
- Añadir tipos de cuantización sin kernel y test propios.

## Experimento de escritura conjunta de K y V

En OpenCL, `--fuse-kv` activa una copia conjunta de las claves y los valores
a sus dos buffers de caché. Cada capa ahorra un despacho por paso de decode
y uno por lote de prefill. La dimensión contigua del tensor corresponde a
la primera dimensión del despacho. El tipo de la caché sigue siendo float32.

Para reproducir el piloto en la UHD 620, ejecutar desde la raíz del proyecto
con el mismo binario en ambos brazos. Alternar el orden y añadir
`--fuse-kv` solo en el candidato.

```bash
"inference engine/build/ihengine" bench \
  --model workspace/models/SmolLM2-135M-Instruct-Q8_0.gguf \
  --backend opencl_gen9 --prompt "The quick brown fox jumps over the lazy dog" \
  --context 128 --pp 32 --tg 16 --repeat 3
```

Garlic LLM usa envíos de comandos específicos de PS4, pesos residentes, Q3 en
gate/up y una cabeza MTP que propone tokens para verificación conjunta. Aquí
la hipótesis es que reducir envíos con OpenCL beneficia el decode corto.
El piloto local QP-01B de Q3 en gate/up ya observó un aumento del 4,95 % en
perplejidad con Llama 1B. La especulación MTP requiere un modelo con esa cabeza.
[Implementación de Garlic LLM](https://github.com/leonardo-alegria/garlic-llm/tree/ce3c1497d35db882dae2e86b4fca6fbddc6b2482)
