# Comparativa CPU vs OpenCL vs ihengine (2026-12-01)

Host: Dell Latitude 3400, i5-8265U, UHD 620 (8086:3ea0), NEO 23.43.
llama.cpp: build CPU y `build-opencl` del mismo checkout (`8e23278`).
ihengine: motor propio OpenCL Gen9 (build actual).

## Perplejidad MoE (ctx128, 4 chunks, tinyshakespeare)

Protocolo de decisión: 128 de contexto y 4 chunks (252 tokens puntuados), mismo
corpus en los tres motores. Menor es mejor.

| Modelo | llama.cpp CPU | llama.cpp OpenCL | **ihengine GPU** | ihengine vs OpenCL | ihengine vs CPU |
|---|---:|---:|---:|---:|---:|
| OLMoE-1B-7B Q4_K_M | 2,4856 ± 0,27 | 2,5610 ± 0,28 | **2,4666** | **−3,7 %** | −0,8 % |
| Granite 3.1 3B-A800M Q4_K_M | 6,6050 ± 1,04 | 6,7243 ± 1,08 | **6,6097** | **−1,7 %** | +0,07 % |

Lectura: en MoE el motor está **a la par de llama.cpp CPU** (OLMoE incluso por
debajo) y **por debajo de llama.cpp OpenCL** en ambos modelos. No hay déficit de
calidad MoE que corregir.

### Por qué ctx64/1 chunk no sirve de gate

Con 64 de contexto y 1 chunk solo se puntúan **31 tokens**; el PPL se mueve
±0,4 entre variantes puramente numéricas. En esa muestra ihengine daba 3,5506
frente a 3,4932 de OpenCL (+1,64 %) y 5,2263 frente a 5,0423 en Granite
(+3,65 %). Con 252 tokens la diferencia se invierte. Los valores de ctx64/1 se
conservan como *smoke* de regresión (comparación rápida antes/después de un
cambio), nunca como gate de calidad. Evidencia:
`workspace/diagnoses/ppl-protocol-20261201/`.

## Perplejidad densa (ctx64, 1 chunk, tinyshakespeare)

| Modelo | llama.cpp CPU | llama.cpp OpenCL | **ihengine GPU** | ihengine vs OpenCL | ihengine vs CPU |
|---|---:|---:|---:|---:|---:|
| Llama 3.2 1B Q4_K_M | 19,5727 | 19,8906 | **19,8921** | **+0,008 %** | +1,63 % |
| SmolLM2-135M Q8_0 | 32,3175 | 32,4256 | **32,4262** | **+0,002 %** | +0,34 % |

En densos el motor **iguala a llama.cpp OpenCL**; la diferencia con CPU es la
misma que ya tiene OpenCL, no un defecto del motor.

## Throughput (pp32 / tg4, tok/s)

llama.cpp: `llama-bench -p 32 -n 4 -r 1` (prompt sintético).
ihengine: `bench --pp 32 --tg 4 --repeat 1` (prompt de texto).

| Modelo | llama CPU pp/tg | llama OpenCL pp/tg | **ihengine pp/tg** | Decode vs OpenCL |
|---|---:|---:|---:|---:|
| Llama 3.2 1B Q4_K_M | 133,09 / 25,54 | 24,46 / 6,40 | **28,15 / 16,69** | **2,61×** |
| SmolLM2-135M Q8_0 | 740,97 / 161,34 | 238,95 / 43,01 | **175,37 / 73,04** | **1,70×** |
| OLMoE-1B-7B Q4_K_M | 79,67 / 24,09 | 37,47 / 7,90 | **18,08 / 11,13** | **1,41×** |
| Granite 3.1 3B-A800M Q4_K_M | 102,05 / 33,85 | 44,65 / 8,52 | **22,72 / 17,10** | **2,01×** |

- **Decode:** ihengine es 1,4–2,6× más rápido que llama.cpp OpenCL en esta iGPU.
- **Prefill:** ihengine va de 0,48× (OLMoE) a 1,15× (1B) de llama.cpp OpenCL.
  El prefill MoE agrupado ayuda, pero sigue por debajo del OpenCL de llama.cpp.
- **H4m (2026-12-01):** reutilización de pesos para 4 tokens en el prefill MoE
  (`_t4`): OLMoE **16,65 → 22,14 tok/s** y Granite **20,92 → 26,87** (+33 % y
  +28 %), con PPL y tokens idénticos. Los ratios de prefill frente a OpenCL
  suben a **0,59×** y **0,60×**.
- **CPU:** es más rápida que ambas rutas GPU en estos modelos pequeños/MoE
  (los pesos caben en RAM y no compiten con el ancho de banda de la iGPU).

## Estado general del motor

- **Arquitecturas:** llama, qwen2, qwen3, smollm3, granitemoe, olmoe.
- **Tokenizer:** gpt2/gpt2-like (`refact`, `olmo`, `smollm`), llama3, qwen2 y
  SentencePiece `llama` (`stories260K` 10/10).
- **MoE:** router, top-8, expertos 3D Q4_K/Q6_K, batch de expertos y prefill
  agrupado; Granite y OLMoE ejecutan en la iGPU.
- **OLMoE:** tokenizer 10/10, tokens `[47111, 570, 13]` = llama.cpp,
  `compare-logits` **pass** con el gate denso (top1 1,00, max_abs 0,9075,
  KL 0,00933).
- **Granite:** perfil MoE explícito (top1 1,00, max_abs 3,06, KL 0,036);
  PPL 6,6097 (ctx128/4) frente a 6,6050 de llama.cpp CPU.
- **Densos:** 1B, Qwen2.5, Qwen3 y SmolLM2 pasan PPL/logits contra la
  referencia; el 1B coincide con llama.cpp OpenCL en PPL.

## Ruta de acumulación

El port Intel de los kernels de experto (`--moe-intel`) deja el PPL igual
(OLMoE 3,550605 vs 3,550603; Granite 5,226353 vs 5,226349).

La diferencia observada en la capa 0 **no es un defecto del motor**: frente a
una referencia float64 del mismo tensor y la misma activación, el GEMV de Q del
motor coincide al bit (`max_abs 0,0`), mientras llama.cpp se desvía 0,0015. Tras
QK-norm y RoPE esa desviación de llama.cpp se amplifica hasta 0,0827. Portar
los kernels Intel de Q/K/V habría importado ese ruido, no corregido el nuestro;
se descarta. Evidencia: `workspace/diagnoses/ppl-protocol-20261201/`.

## Límites de la comparación

- llama-bench usa prompt sintético; ihengine usa un prompt de texto. Los
  tok/s absolutos dependen de la carga y la térmica del host; el orden de
  magnitud y los ratios son la lectura útil.
- llama.cpp CPU usa todos los hilos (4); ihengine CPU no se usa aquí.
- Una sola sesión y host; no se extrapola a una HD 620 Kaby Lake.
