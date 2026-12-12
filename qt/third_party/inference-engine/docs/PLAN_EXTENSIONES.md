# Plan de extensiones del motor propio (M5.5–M8)

Este documento integra cuatro líneas propuestas para el motor propio. No
sustituye el SDD `intelHD_IA_SDD_Motor_Propio_Gen9_v0.2.md`; lo extiende con
experimentos, gates y dependencias explícitas. La regla sigue siendo la del
laboratorio: una variable por campaña, calidad antes que velocidad, nada se
promociona con 5 pares exploratorios.

> **Estado (2026-12-08):** buena parte de M5.5–M8 ya está en `main` (offload,
> streaming, mmap, KV f16/q8/paged, Flash Attention, SG8/SG16, G2/G3 y
> `serve`). Este documento conserva el diseño y los criterios; el estado vivo
> está en [`../../docs/ESTADO_ACTUAL.md`](../../docs/ESTADO_ACTUAL.md).

## Principios

- **Recurso escaso:** la UHD 620 comparte RAM y ancho de banda con la CPU. En
  esta iGPU el presupuesto primario es **bytes por token**, no VRAM dedicada.
- **Calidad primero:** PPL/KL/top-1 y tareas deterministas antes de mirar tok/s.
- **Medición:** pp/tg separados, cola sin profiling, pares alternados, sin dos
  jobs GPU simultáneos. Los tiempos de `trace` son atribución, no promoción.
- **Python:** solo laboratorio (`tools/`, `ihlab`); el motor nativo no importa
  Python ni lo usa por token.

## A. Precisión por tensor y frontera de Pareto

**Hipótesis:** una distribución de tipos por tensor que gaste más bits en las
matrices que dominan la calidad y menos en las que no, puede reducir bytes/token
sin superar el gate de PPL.

**Estado actual del motor:** el GGUF fijado ya es mixto (34 F32, 96 Q4_K,
17 Q6_K); los kernels GPU validados son Q4_K y Q6_K. El parser conoce más tipos,
pero **no se declara soporte GPU de Q5_K/Q8_0 (Q3_K ya tiene kernel y gate 7B)** hasta que tengan kernel y
test propios.

**Experimento `QP-01` (laboratorio, llama.cpp):**

1. Partir de una fuente de alta precisión (Q8_0/F16), no de un Q4 ya
   requantizado. El piloto usa `SmolLM2-135M-Instruct-Q8_0.gguf`.
2. Generar 4–5 variantes con `llama-quantize --tensor-type` (regex) y
   `--tensor-type-file` si hace falta:
   - `Q4_K_M` control;
   - `Q4_K_M` + `Q3_K` en `blk.*.ffn_gate/ffn_up` (el patrón del repo);
   - `Q4_K_M` + `Q6_K` en gate/up (protección de calidad);
   - `Q5_K_M`;
   - `Q3_K_M`.
3. Medir por variante: bytes del fichero, `bytes/token` (pesos leídos por
   token), PPL en corpus fijo, pp128 y tg32 CPU, y RSS.
4. Publicar tabla + CSV + SVG de Pareto (bytes/token × PPL, tok/s como tercera
   dimensión). No mezclar modelos ni corpus.

**Gate:** una variante solo pasa a kernel propio si PPL ≤ +1 % frente al
control del mismo modelo/corpus y no pierde memoria; después se implementa el
tipo en GPU y se repite el gate completo. La frontera es un resultado aunque
ninguna variante gane.

**Confirmación de 32 chunks (una pasada por punto, CPU):** Q4_K_M 39,6858
PPL / 12,87 tg; Q5_K_M 38,4016 (−3,24 %) con +13,0 % bytes y 9,39 tg (−27,0 %);
Q6_K gate/up 39,0348 (−1,64 %) con +17,3 % bytes, pp +11,0 % y tg −3,3 %.
Q4_K_M sigue siendo el mejor decode; Q5/Q6 no se promocionan. Evidencia:
`workspace/diagnoses/quant-pareto-1b-20261128/confirmation-32chunks.json`.

**Variante Q6_K gate/up en el motor propio:** el GGUF mixto Q4_K/Q6_K pasa
`validate`, greedy `[2268,40]`, logits GPU 19/19 (max abs 0,8780, KL 0,00304) y
PPL GPU 27,7674 frente a llama.cpp 28,5399 (−2,71 %). La ruta GPU ya soporta
ambos tipos; el coste es +17,3 % de pesos. En 5 pares pareados del motor propio,
Q6 gate/up dio **0,82× prefill** y **0,345× decode** frente al control Q4_K_M:
se rechaza para decode y no se adopta. Evidencia:
`workspace/diagnoses/engine-native-m5-q6gateup/`.

**Piloto K-quant del 1B (2026-11-28, 8 chunks ctx512, CPU):** con fuente
Q8_0 y cinco variantes válidas, Q3_K en gate/up costó **+4,95 % PPL** y bajó tg
(14,1 vs 16,0) pese a ahorrar 8,9 % de bytes; Q6_K en gate/up mejoró PPL
(−1,84 %) pero costó +17,3 % de bytes y bajó pp/tg; Q5_K_M dio −3,58 % PPL con
+13,0 % de bytes y tg 10,4 vs 16,0; Q3_K_M +11,6 % PPL. Las CIs (±2,8–3,1)
solapan: **nada se selecciona** con 8 chunks. Evidencia:
`workspace/diagnoses/quant-pareto-1b-20261128/`.

**Resultado del piloto SmolLM2 (2026-11-28):** SmolLM2-135M Q8_0, 5 variantes
Q8_0/Q5_0/Q4_0, 32 chunks ctx512, CPU. Todos los puntos quedaron en la
frontera 3D (bytes, PPL, tg): Q4_0 89,94 MB / PPL 40,0263 / 114,1 tg tok/s;
Q4_0+gate-up Q5_0 96,58 MB / 38,2195 / 80,9; Q5_0 103,21 MB / 35,0748 / 90,0;
Q5_0+gate-up Q8_0 123,12 MB / 34,4399 / 82,7; Q8_0 143,03 MB / 33,0951 / 91,1.
El control Q4_0 registrado (fuente limpia) da PPL 37,2427, frente a 40,0263 del
Q4_0 requantizado desde Q8_0: la ruta de cuantización importa. **No se elige
tipo**; falta una fuente Q8_0/F16 del 1B con `ne0` múltiplo de 256.
Evidencia: `workspace/diagnoses/quant-pareto-20261128/`.

## B. Caché de atención cuantizada

**Hipótesis:** K/V en q8_0/q4_0 reduce bytes de KV y permite contexto largo en
la iGPU; V en q4 exige Flash Attention y puede costar calidad.

**Estado actual del motor:** KV es float32 denso; `attention_scores_f32` y
`attention_out_f32` leen `float`. No hay ruta q8/q4 y no se fingirá una.

**Experimento `KVQ-01` (control llama.cpp):**

- Verificar el build para `-ctk`/`-ctv` y `-fa on`; V q4 solo si Flash
  Attention está operativo y verificado.
- Contextos cortos (128/512) y largos (4K/8K/16K según modelo), misma semilla,
  mismo corpus y mismo modelo.
- Medir PPL/KL, memoria del proceso, TTFT, pp y tg. Registrar que en contexto
  corto la diferencia esperada es pequeña o nula; eso también es dato.
- Con el motor propio, solo después: tipo/layout de KV en `KVCacheSpec`,
  kernels de escritura/lectura cuantizada, atención que lea ese layout y test
  de `prefill→decode` y límite de contexto. Un tipo no probado devuelve
  `unsupported`, nunca se convierte a f32 en silencio.

**Smoke corto (ctx32/2 chunks):** q8_0 31,2031 y q4_0 35,8796 frente a 31,3056
f16; 30 tokens, IC amplio.

**Contexto largo (SmolLM2-135M, 1 chunk, CPU, `-fa on`):** a 4096, f16
31,8211 / q8_0 31,7470 (−0,23 %) / q4_0 32,6856 (+2,72 %); a 8192, f16
26,5358 / q8_0 26,5611 (+0,10 %) / q4_0 27,0766 (+2,04 %). Los tiempos de pared
y RSS de 8192 pueden incluir carga concurrente del host; **no** se usan como
conclusión de velocidad. La calidad sí es utilizable. El motor propio sigue sin
KV cuantizada. Evidencia:
`workspace/diagnoses/kvq-20261128/long/kvq-summary.json`.

**Gate:** calidad dentro del gate, sin regresión de memoria, y ventaja
demostrada solo en el contexto donde se mide. No extrapolar a contextos cortos.

## C. Decodificación especulativa

**Hipótesis:** proponer varios tokens y verificarlos en un batch puede reducir
el coste de decode, siempre que la verificación sea exacta y la aceptación
compense el trabajo extra.

**Estado actual:** el build fijado soporta `--spec-type draft-mtp`,
`draft-simple`, `draft-eagle3` y variantes `ngram-*`. El modelo fijado
(Llama 3.2 1B) **no tiene cabeza MTP**, así que MTP no aplica a este GGUF.

**Experimento `SPEC-01` (laboratorio):**

1. Primero una alternativa sin modelo borrador: `ngram-simple`/`ngram-map-k`
   sobre el mismo modelo, con prompts que tengan repetición real.
2. Después, si hay pareja de tokenizer compatible, un draft pequeño (el caso
   histórico del laboratorio es 8B target + 1B draft). Verificar que el
   tokenizer y el vocabulario son compatibles antes de medir.
3. Medir aceptación, TTFT, pp, tg, memoria y ventanas de 1–3 min. Alternar
   orden y ejecutar con el sistema quieto: cualquier carga concurrente compite
   por ancho de banda y ya se observó contención al lanzar dos jobs GPU.
4. Solo si el laboratorio confirma, diseñar la ruta en el motor propio:
   propuesta, verificación en batch y rechazo exacto. No se implementa antes.

**Primer smoke (2026-11-28):** `--spec-type ngram-simple` es aceptado por el
build fijado con el 1B (exit 0), pero no se capturaron aceptación, TTFT ni TG
comparables; MTP no aplica porque el GGUF no tiene cabeza MTP. Evidencia:
`workspace/diagnoses/spec-20261128/`. No hay afirmación de mejora.

**Gate:** verificación exacta (lossless), ≥5 pares exploratorios, ≥10 de
confirmación y sin regresión sostenida. El smoke corto no promociona.

## D. Referencias NumPy por kernel

**Hipótesis:** una implementación independiente en NumPy permite separar un
fallo de kernel, de driver o de un parche de punteros (`uchar * scales`).

**Implementado:** `tools/reference/numpy_reference.py`:

- lector GGUF mínimo independiente (sin `gguf-py`);
- de-cuantización Q4_K/Q6_K y operadores RMSNorm, RoPE, softmax y atención;
- `--check-fixtures` contra las fixtures reales del motor;
- `--compare` contra la salida cruda de
  `ihengine matvec --raw-output`, con tolerancia declarada.

`tools/reference/numpy_forward.py` añade el forward completo float32
(`llama`/`qwen2`), la comparación con `ihengine run --logits-output` y, con
`--llama-logits`, la comparación del oráculo con el helper de `llama.cpp`.

**Uso típico:**

```bash
../.venv/bin/python tools/reference/numpy_reference.py --check-fixtures
ihengine matvec --model M --tensor blk.0.ffn_gate.weight --rows 32 \
  --raw-output /tmp/w.raw
../.venv/bin/python tools/reference/numpy_reference.py \
  --model M --tensor blk.0.ffn_gate.weight --rows 32 \
  --compare /tmp/w.raw --tolerance 5e-3
```

**Extensiones:** añadir referencias de Q5_K cuando existan variantes,
atención GQA completa y KV cuantizada. `numpy_forward.py` ya cubre `llama` y
`qwen2` (NeoX RoPE, biases Q/K/V, `output.weight` no atado) y acepta
`--llama-logits` para separar un fallo del motor de la ruta cuantizada de
`llama.cpp`. Toda referencia nueva entra con tolerancia y caso de borde antes
de comparar velocidad.

## Orden de trabajo

| Tramo | Trabajo | Estado | Cierre |
|---|---|---|---|
| M5.5 | `REF-01` NumPy + `QP-01` Pareto con llama.cpp | ejecutado | sin tipo seleccionado; Q4_K_M sigue siendo el mejor decode |
| M6 | `KVQ-01` q8/q4 + contexto largo; 7B/8B con presupuesto | cerrado en lo planificado | KV medida; 8B con prefill validado contra NumPy (16/16, 2,2e-4), PPL pass hasta 4 chunks (4,55458 vs 4,6966) y dos pares sostenidos de 180 s (~3,23× prefill) con throttling térmico severo; política térmica implementada (abort 92 °C/cooldown 84 °C) y **5/5 parejas** de 180 s sin abortos (tiled 2,53× prefill, decode 0,997×); no es promoción de producción; Qwen2.5-7B ejecuta y su gate de calidad pasa con 8 chunks (5,54338 vs 5,5620, −0,335 %; 10/10 frente al oráculo NumPy), sin promoción de rendimiento |
| M7 | `SPEC-01` ngram/draft; motor propio solo tras confirmar | solo flags | ngram aceptado sin campaña; MTP no aplica; borrador 1B rechazado en sostenido |
| M8 | kernels Q5_K (Q3_K ya hecho) en el motor | no iniciado/bloqueado | requiere tipo seleccionado y gates M2/M3; el Pareto no elige tipo |

## Roofline y MoE (plan 2026-11-30)

Prioridad nueva, integrada desde la revisión del 2026-11-30:

| Orden | Trabajo | Gate |
|---|---|---|
| P0 | `ROOF-01` ancho de banda 1B | **hecho:** techo 28 GB/s; Q4_K 7,15 (25 %), Q6_K 5,85 (21 %), Q8_0 5,51 (20 %) |
| P0.5 | **H4c:** vectorizar Q4_K/Q8_0, desenrollar bloques; repetir ROOF-01 | **hecho y adoptado:** decode 1B +12,3 % (10 pares), SmolLM2 +17,8 %; Q4_K 29,7 %, Q6_K 23,0 %, Q8_0 24,1 % del techo; sigue <50 % |
| P0.6 | **H4d/H4g:** GEMV por subgrupo de 8 lanes; Q4_K con `dot−minv·Σx` | **hecho y adoptado:** 1B **+67,7 %** (10 pares), SmolLM2 Q6_K +66,8 %, Q8_0 +60,1 %; Q4_K 41,7 %, Q6_K 40,5 %, Q8_0 41,0 % (H4d) |
| P0.7 | **H4h:** tile t8 de Q6_K vectorizado | **hecho y adoptado:** prefill 1B **+14,6 %** (9 pares válidos), decode neutro, gate 38/38 |
| P0.8 | **H4i:** tile t8 de Q4_K vectorizado + `both-vec` | **hecho y adoptado:** prefill 1B **+93,5 %** frente al default anterior (10 pares), decode neutro, gate 40/40 |
| P1 | Tokenizer SentencePiece (stories260K y otros SPM) | **hecho:** `stories260K` valida y 10/10 vs `llama-tokenize`; test unitario en CTest; no compite por GPU |
| P2 | MoE Granite-3.1-3B-A800M: router, top-k, expertos, suma ponderada, layout 3D | **forward GPU + batch + prefill agrupado:** gate 126/126, PP32 22,7 tok/s; perfil MoE provisional pasa (top1 1,00, KL 0,036, PPL +8,31 %); gate denso no |
| P3 | MoE OLMoE (64 expertos, QK-norm) | **hecho:** 64 expertos/top-8, QK-norm completa, RoPE NeoX; gate 174/174 y compare-logits pass; PPL +4,50 %, PP32 18,1 tok/s |
| Aparcado | Gemma 4, Qwen3.5, más campañas de cuantización, Q5_K | fuera del objetivo actual; diseño en [`PLAN_ARQUITECTURAS_PENDIENTES.md`](PLAN_ARQUITECTURAS_PENDIENTES.md) |

El detalle del roofline y del plan MoE está en
[`SDD_OPTIMIZACION_DECODE_GEN9.md`](SDD_OPTIMIZACION_DECODE_GEN9.md) §9.

## M6 preflight y ejecución del 8B

Llama 3.1 8B Q4_K_M valida (66 F32/193 Q4_K/33 Q6_K) con 4,91 GB de pesos;
la proyección es 5,02 GB a ctx512 y 5,49 GB a ctx4096 (KV f16 131.072 B/token).
Ya se ejecutó en la UHD 620 y genera `[0,358]` como llama.cpp. Se añadió
`embedding_q4k_f32` porque el `token_embd` del 8B es Q4_K, no Q6_K. El gate
original fallaba solo en la fila 0 (BOS): top-1 3/4, max abs 5,29, KL 0,065.
**Resuelto el 2026-11-29:** un forward NumPy independiente coincide con el motor
en **16/16 filas** (max abs 2,2e-4); el motor y NumPy dan ambos 15/16 frente a
`llama.cpp`, con la misma discrepancia en BOS. La fila BOS del helper de
`llama.cpp` es el artefacto de referencia, no el motor. El gate operativo de
`llama.cpp` pasa con `--skip-bos` (**17/17**, max abs 0,578, KL 0,00165) y deja
la fila omitida en la evidencia. El prefill del 8B queda validado numéricamente
y la **PPL también pasa**: ctx128/4 chunks, 252 tokens, **4,55458** frente a
**4,6966** de `llama.cpp` (**−3,02 %**, gate ≤+1 %); ctx128/2 da 3,62407 vs
3,7255. Dos pares exploratorios de 180 s (pp8/tg2; baseline vs tiled) dan tiled
**1,071** frente a baseline **0,332** tok/s de prefill (~3,23×) y decode
~1,05×, pero la CPU alcanza 81–92 °C y el tiled colapsa al final (**+96,9 %**
prefill, **+233 %** decode): es throttling térmico, no un resultado de kernel.
El primer par no registró temperatura porque el lector de sysfs rechazaba el
salto de línea; ya está corregido. La política térmica (abort 92 °C/cooldown
84 °C) cierra la confirmación con **5/5 parejas** de 180 s sin abortos (tiled
2,53× prefill, decode 0,997×); el soporte de producción sigue sin declararse.
Qwen2.5-7B ejecuta en el motor y su gate de calidad ya pasa con 8 chunks
(**5,54338 vs 5,5620**, −0,335 %; **10/10** frente al oráculo NumPy, max abs
5,09e-4); no es una promoción de rendimiento.
Evidencia: `workspace/diagnoses/engine-native-m6-preflight/`,
`engine-native-m6-8b/` (`ppl-128-4chunks-gpu-gate.json`,
`sustain-180-*.json`) y
`engine-native-qwen25-7b-quality-20261130/`.

## E. Ruta de modelos pequeños (Motor 3)

La prioridad para modelos de 0,1B–1B es usar los shaders Gen9.5 con kernels
propios y reducir lanzamientos. **Estado:** `SmolLM2-135M` ejecuta en la UHD
620 en Q8_0/Q4_K_M/Q4_0/Q6_K/Q5_1; tokenizer `smollm` 10/10, gate por tipo real
27–42 casos según el GGUF, logits CPU vs GPU 10/10 y PPL idéntica en cada
cuantización. `add_rmsnorm_f32` fusiona residual+RMSNorm y E3-4 añade QKV y
gate/up+SwiGLU en un despacho. E3-5 añade RMSNorm workgroup (0,104→0,0055 s) y
atención fusionada (3.144→2.664 lanzamientos); E3-6 confirma el pareado
CPU/OpenCL con 10 bloques (pp +813,3 %, tg +550,6 %, calidad pass, RSS −70,1 %,
veredicto `confirmed_improvement`). El plan, hitos y límites están en
[`PLAN_MOTOR3_PEQUENOS.md`](PLAN_MOTOR3_PEQUENOS.md). No se repiten campañas de
7B/8B en esta ruta.

## Lo que no se hará

- No se declara un tipo soportado solo porque el parser lo lea.
- No se compara una variante cuantizada contra otra base/modelo/corpus.
- No se usan tiempos con profiler para promocionar tok/s.
- No se ejecutan dos jobs GPU a la vez.
- No se presenta un smoke de 20 s como mejora sostenida.
