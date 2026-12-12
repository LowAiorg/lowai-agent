# 🚀 intelHD engine — Informe de estado · 05/12/2026

**Adjunto para el grupo:** `INFORME_TELEGRAM_20261205.pdf` (6 páginas, diseño listo para móvil).
**Versión de este archivo:** Markdown para leer o copiar/pegar. El mensaje corto de abajo está pensado para Telegram.

> **Nota de vigencia (2026-12-08):** este informe es una **foto histórica** del
> 05/12/2026 (motor 0.9.0). La release publicada es **0.11.0** y `main`
> (`d84c0e4`) mide **917/917** checks C++ (sin el GGUF SPM opcional), con
> `serve`, scheduler batched, MCP y SG16/SG8 t8. El estado canónico está en
> [`../../docs/ESTADO_ACTUAL.md`](../../docs/ESTADO_ACTUAL.md) y el mapa en
> [`../../docs/INDICE_DOCUMENTACION.md`](../../docs/INDICE_DOCUMENTACION.md).

---

## 📣 Mensaje corto para el grupo

Versión limpia para copiar/pegar (también está en `INFORME_TELEGRAM_20261205_mensaje.txt`).

🚀 intelHD engine — estado 05/12/2026

Motor de inferencia propio en C++17 para la Intel UHD 620 (Gen9.5). Sin Python en el camino crítico.

📊 NÚMEROS
• 248/248 tests en el host actual (263 con fixtures opcionales)
• 11 arquitecturas: Llama, Qwen2/3, Qwen3-MoE, SmolLM3, Granite MoE, OLMoE, Mixtral, Gemma 3, LFM2 y Mamba-3
• 106 kernels OpenCL · 19,9k líneas de C++ · paquete `.deb` de ~1 MB
• v0.9.0 · Apache-2.0

🏁 HITOS
✅ M0–M5 completos: contratos, tokenizer, CPU float32, operadores OpenCL, modelo completo, timeline/bench y Q6_K tiled.
🟡 M6 · Llama 3.1 8B: prefill validado 16/16 contra NumPy, PPL −2,23 % (8 chunks) y 5/5 parejas térmicas con 2,53× prefill. Falta la campaña de 32 chunks.
✅ Motor 3 (E3-1…E3-6): SmolLM2 CPU→OpenCL con +813 % prefill y +551 % decode.
✅ Gemma 3 (270M/1B/4B), LFM2.5-230M y Mamba-3 MIMO ya ejecutan.

⚡ RENDIMIENTO DESTACADO (pp32/tg8, UHD 620)
• Gemma 3 270M OpenCL: 156,1 / 20,6 tok/s
• Gemma 3 1B OpenCL: 28,7 / 3,5 tok/s
• LFM2.5 230M OpenCL: ~122 / ~50 tok/s
• Mamba-3 187M CPU: ~16 / ~13 tok/s
• Qwen2.5 7B CPU cuantizada: 5,8 / 3,9 tok/s
• Llama 3.1 8B CPU cuantizada: 5,7 / 3,6 tok/s

✅ CALIDAD
PPL ≤ +1 % en los gates cerrados: Gemma 3 4B −0,13 % (32 chunks), 270M −1,79 %, 1B +0,61 %, Qwen2.5 7B −0,335 % (8 chunks), Llama 3.1 8B −2,23 % (8 chunks), LFM2.5 −0,65 % y Mamba-3 −0,002 % vs la referencia PyTorch.

⚠️ LÍMITES
• El 8B aún no es producción: falta la campaña de 32 chunks y no hay sensor de GPU.
• CPU 7B/8B: 0,48–0,52× decode frente a `llama.cpp`.
• KV en f32; f16/q8 pendientes → 32k/128k bloqueados.
• Sin Flash Attention, mmap, offload ni backend auto.

🎯 SIGUIENTE
S1 KV f16 + last-logits CPU · S2 context auto · S3 Flash Attention + SWA · S4 KV paginada · S5 mmap/offload · S6 Gemma 4 · S7 Qwen3.5.

📄 Informe completo (6 páginas) adjunto en PDF.

---

## 📌 Resumen ejecutivo

`ihengine` es un motor de inferencia propio para la Intel UHD Graphics 620 (Gen9.5), escrito en **C++17**. Cubre el camino completo: lectura de GGUF v2/v3, tokenizers BPE/SPM, planificación y presupuesto de memoria, referencia CPU float32, CPU cuantizada con AVX2+FMA/OpenMP, runtime OpenCL nativo y modelo completo en GPU. No hay Python en el camino crítico.

El estado de diciembre es sólido en modelos pequeños y medianos: **Gemma 3 (270M/1B/4B), LFM2.5-230M, Mamba-3 MIMO 187M, Qwen2.5 3B/7B y Llama 3.1 8B** ejecutan y tienen gates de calidad. El 8B ya valida prefill contra un oráculo NumPy independiente y tiene confirmación térmica, pero **todavía no se declara producción**: faltan 32 chunks y un sensor de GPU.

---

## 🖥️ Host y números del proyecto

| Métrica | Valor |
|---|---|
| CPU | Intel Core i5-8265U, 4C/8T, 1,60–3,90 GHz, AVX2 |
| RAM | 22 GiB |
| GPU | Intel UHD Graphics 620, Gen9.5, 24 EU, `8086:3ea0` |
| OpenCL | NEO legacy1 24.35 + IGC 1.0.17791.18 |
| SO | Ubuntu 26.04, kernel 7.0.0-44-generic |
| Motor | `ihengine 0.9.0` |
| Paquete | `ihengine_0.9.0-1_amd64.deb` (~1 MB) |
| Tests | **248/248** en el host actual; hasta **263** con fixtures opcionales |
| Código | **19.879 líneas** de C++17 en **65 archivos** fuente |
| Kernels | **106 kernels** OpenCL en 4.731 líneas de C |
| Commits | 28 (del 29/11/2026 al 04/12/2026) |
| Licencia | Apache-2.0 |

> El último runtime que soporta Gen9.5 es la rama **legacy1 24.35**. La rama mainline 26.x ya no incluye Gen9; el baseline del hardware queda congelado ahí.

---

## 🏁 Hitos del motor

### ✅ M0 · Contratos, GGUF y tokenizer
- Manifiesto GGUF v2/v3, descriptores, alineación, shards y SHA-256.
- Tokenizer BPE byte-level GPT-2/Llama-3, SPM y pre-tokenizadores `gpt2`, `llama3`, `smollm`, `qwen2`, `lfm2`, `refact/olmo`.
- Gate **10/10** contra `llama-tokenize`, incluidos acentos, emoji, código y tokens especiales.

### ✅ M1 · Referencia CPU y calidad
- Forward Llama completo en CPU float32.
- Logits **19/19** top-1; max abs 0,75865; KL media 0,002063.
- PPL **37,9172** vs **38,1341** de `llama.cpp` (**−0,569 %**).
- Generación greedy idéntica a `llama.cpp` CPU.

### ✅ M2 · Operadores OpenCL
- Gate por **tipo real** de cada tensor del GGUF, no por nombre de capa.
- 1B **32/32**; Qwen2.5-3B **32/32**; SmolLM2 Q8_0 **27/27**; Q4_K_M **42/42**; Q4_0 **37/37**; Q6_K **32/32**; Q5_1 **32/32**.
- Errores máximos entre `1e-7` y `3,2e-5` en matvec, embedding, RoPE, atención, softmax, SiLU, QKV y SwiGLU.

### ✅ M3 · Modelo completo en la UHD 620
- Pesos Q4_K/Q6_K residentes en GPU, KV float32 en buffers de dispositivo.
- Logits **19/19** frente a `llama.cpp` CPU; greedy idéntico.
- PPL ctx32/2 chunks: **30,4756** vs **31,3056** (**−2,65 %**).

### ✅ M4 · Timeline y bench
- Timestamps `queued/submit/start/end` por evento, dominios host/device separados y JSONL.
- Bench `pp/tg` con repeticiones, mediana, RSS/PSS y ventana sostenida sin profiling.

### ✅ M5 · Q6_K tiled
- 10 pares de confirmación: prefill **2,09 → 6,93 tok/s** (**3,31×** mediana), decode **1,0007×**.
- Ventana sostenida de 300 s: tiled **6,95/2,33 tok/s** con menos deriva que el baseline.
- El tile Q4_K también pasa el gate numérico, pero a nivel de modelo empeora el prefill; queda como variante experimental.

### 🟡 M6 · Llama 3.1 8B
- 66 F32 / 193 Q4_K / 33 Q6_K, 4,91 GB de pesos.
- Prefill validado contra un forward NumPy independiente: **16/16 top-1**, max abs **2,22e-4**.
- Gate operativo con `--skip-bos`: **17/17**, max abs 0,578, KL 0,00165.
- PPL 8 chunks: **4,97192** vs **5,0855** (**−2,23 %**); 4 chunks daba **4,55458** vs **4,6966** (**−3,02 %**).
- 5/5 parejas térmicas de 180 s: **2,53× prefill**, decode **0,997×**, 0 abortos, 84–92 °C.
- **No es promoción de producción:** faltan 32 chunks y no hay sensor de GPU.

### ✅ Motor 3 · modelos pequeños (E3-1…E3-6)
- SmolLM2-135M en Q8_0/Q4_K_M/Q4_0/Q6_K/Q5_1; tokenizer 10/10; PPL idéntica entre CPU y OpenCL.
- E3-4: QKV y gate/up+SwiGLU fusionados; prefill de 10 tokens baja de 513 a **393 lanzamientos**.
- E3-5: RMSNorm workgroup (0,104 → **0,0055 s**) y atención fusionada (3.144 → **2.664 lanzamientos**).
- E3-6: 10 bloques pareados: prefill **12,865 → 117,014 tok/s** (**+813,3 %**), decode **3,509 → 22,847** (**+550,6 %**), calidad pass.

### ✅ Optimizaciones de decode (H1–H4i)
- **H2 `--last-logits`**: adoptado por defecto; **+19,4 % prefill** en SmolLM2 y **+30,3 %** en 1B.
- **H4c** GEMV vectorizado: **+12,3 % decode** en 1B y **+17,8 %** en SmolLM2.
- **H4d/H4g** GEMV por subgrupo de 8 lanes: **+67,7 % decode** en 1B (7,85 → 13,16 tok/s); **+66,8 %** en SmolLM2 Q6_K.
- **H4h** tile Q6_K vectorizado: **+14,6 % prefill**.
- **H4i** tile Q4_K + Q6_K (`both-vec`): prefill 1B **12,98 → 25,12 tok/s** (**+93,5 %**); es el default.
- **Last-row GEMV**: TTFT de 1B **−9,0 %** (1,322 → 1,195 s) y SmolLM2 **−7,7 %**.
- **H1 `--fuse-kv`** y **H3 `--gpu-greedy`** se descartaron con datos: sin ganancia en la baseline actual.

---

## ⚡ Rendimiento actual (pp32/tg8, UHD 620)

| Modelo | Ruta | Prefill tok/s | Decode tok/s | Nota |
|---|---:|---:|---:|---|
| Gemma 3 270M Q4_K | OpenCL | **156,1** | **20,6** | CPU: 61,0 / 20,0 |
| Gemma 3 1B Q4_K | OpenCL | **28,7** | **3,5** | CPU: 12,1 / 3,2 |
| Gemma 3 4B Q4_K | OpenCL | **4,6** | 2,7 | CPU: 2,9 / **2,7** |
| LFM2.5 230M Q4_K | OpenCL | **~122** | **~50** | conv corta + atención alternadas |
| Mamba-3 MIMO 187M F32 | CPU | ~16 | ~13 | OpenCL solo ≤64 tokens |
| SmolLM2 135M Q8_0 | OpenCL | **161,3** | **52,2** | mediana n=6, tanda corta |
| Llama 3.2 1B Q4_K | OpenCL | 15,4 | 13,4 | mediana n=4, tanda corta |
| Qwen2.5 3B Q4_K | CPU cuantizada | 13,0 | **8,1** | K2200 OpenCL: 11,3 / 2,5 |
| Qwen2.5 7B Q4_K | CPU cuantizada | 5,8 | 3,9 | RSS 4,82 GB |
| Llama 3.1 8B Q4_K | CPU cuantizada | 5,7 | 3,6 | RSS 5,09 GB |

> Los tok/s absolutos dependen del estado térmico y del host. Solo se promocionan campañas pareadas; las cifras de esta tabla son referencia, no una promesa de producción.

### Ganancias pareadas destacadas

- **E3-6 (SmolLM2 CPU→OpenCL):** +813 % prefill, +551 % decode, 10 bloques.
- **H4i (1B):** +93,5 % prefill.
- **H4d/H4g (1B):** +67,7 % decode.
- **H2 (1B):** +30,3 % prefill.
- **H4h (1B):** +14,6 % prefill.
- **Last-row GEMV (1B):** −9,0 % TTFT.
- **M6 q6k-tiled (8B):** 2,53× prefill, decode neutro, 5 parejas.
- **LFM2.5 tiles parciales Q4_K:** −6,6 % en LFM2 y −10,2 % en Llama 1B (pp3).

---

## ✅ Calidad y gates (PPL vs `llama.cpp`, gate ≤ +1 %)

| Modelo | PPL motor | PPL llama.cpp | Delta | Estado |
|---|---:|---:|---:|---|
| Llama 3.2 1B · f32 | 37,9172 | 38,1341 | **−0,57 %** | pass · 2 chunks |
| Llama 3.1 8B · Q4_K | 4,97192 | 5,0855 | **−2,23 %** | pass · 8 chunks; 32 pendiente |
| Qwen2.5 7B · Q4_K | 5,54337 | 5,5620 | **−0,335 %** | pass · 8 chunks; 32 pendiente |
| Qwen2.5 3B · Q4_K | — | — | **−2,27 %** | pass · 32 chunks |
| Gemma 3 270M · Q4_K | 124,764 | 127,0338 | **−1,79 %** | pass · 32 chunks |
| Gemma 3 1B · Q4_K | 86,9782 | 86,4521 | **+0,61 %** | pass · 32 chunks |
| Gemma 3 4B · Q4_K_M | 51,8236 | 51,8889 | **−0,13 %** | pass · 32 chunks + 120 s |
| LFM2.5 230M · Q4_K | 101,557 | 102,221 | **−0,65 %** | pass · 8 chunks; kernels 41/41 |
| Mamba-3 MIMO 187M | 330,037 | 330,030* | **−0,002 %** | pass · PPL 2048 vs PyTorch |
| SmolLM3 3B · Q4_K | 8,70323 | 8,7865 | **−0,95 %** | pass · 8 chunks |
| Granite 3.1 3B-A800M · MoE | 5,22636 | 5,22635* | **≈ 0 %** | fallback sin subgrupos; *histórico |
| Qwen2.5 7B · Q3_K | 13,9479 | 13,9730 | **−0,18 %** | pass · 8 chunks; cabe en 4 GB |

\* En Mamba-3 y Granite la referencia no es la misma corrida de `llama.cpp`; se indica en la columna.

**Lectura honesta:** la PPL va por debajo de `llama.cpp` en casi todos los densos, pero eso no equivale a soporte de producción. Los gates largos (32 chunks) solo están cerrados en Gemma 3 y Qwen 3B; el 8B y el 7B siguen en 8 chunks, y el 8B no tiene sensor de GPU.

---

## 🧩 Arquitecturas y tipos

**Soportadas (11):** `llama`, `qwen2`, `qwen3`, `qwen3moe`, `smollm3`, `granitemoe`, `olmoe`, `mixtral`, `gemma3`, `lfm2`, `mamba3`.

**Planificadas:** `gemma4` y `qwen3.5`.

- **CPU cuantizada:** Q3_K, Q4_K, Q6_K, Q8_0, Q5_0, Q5_1, Q4_0 y Q4_1, con AVX2+FMA y OpenMP.
- **GPU:** los mismos tipos más Q3_K. F16/BF16/Q5_K solo en CPU/parse; Q2_K requiere subgrupos de 8 lanes.
- **Tokenizers:** gpt2, llama3, smollm, qwen2, lfm2, refact/olmo y SPM.
- **Chat:** chatml, llama3, granite, olmo y gemma3. Tools en chatml/llama3.

---

## 📊 Frente a `llama.cpp` y coste de contexto

### Decode en modelos pequeños (pp32/tg4, K2200 histórica)

| Modelo | ihengine | llama.cpp OpenCL | Ventaja |
|---|---:|---:|---:|
| Llama 3.2 1B | 16,7 | 6,4 | 2,6× |
| SmolLM2 135M | 73,0 | 43,0 | 1,7× |
| OLMoE 1B-7B | 11,1 | 7,9 | 1,4× |
| Granite 3.1 3B-A800M | 17,1 | 8,5 | 2,0× |

- ihengine decodifica **1,4–2,6×** más rápido en esta comparación.
- El prefill queda entre **0,48× y 1,15×**.
- **La otra cara:** en CPU 7B/8B el motor queda en **0,48–0,52× decode** y **0,10–0,15× prefill** frente a `llama.cpp` a pp128/tg128. Es el objetivo de la Fase 2 del SDD portable.

### ¿Qué cuesta llevar el contexto a 128k?

| Modelo | Pesos | 128k · f32 | 128k · f16 | 128k · q8 |
|---|---:|---:|---:|---:|
| Llama 3.1 8B | 4,9 GB | 39,3 GB | 22,1 GB | **13,5 GB** |
| Gemma 3 4B | 2,5 GB | 39,0 GB | 19,8 GB | **11,1 GB** |
| Qwen3-30B-A3B | 13,3 GB | 39,1 GB | 26,2 GB | **19,7 GB** |
| Llama 3.2 1B | 0,8 GB | 9,4 GB | 5,1 GB | **2,9 GB** |

> Total estimado: pesos + KV + logits con `last-logits`. En 22 GiB, el 8B a 128k exige KV q8. Por eso **KV f16/q8 es el primer sprint**.

---

## ⚠️ Límites y riesgos

1. **8B sin producción:** 5 parejas de 180 s a pp8/tg2, no 32 chunks; no hay sensor de GPU.
2. **CPU 7B/8B:** 0,48–0,52× decode y 0,10–0,15× prefill frente a `llama.cpp` (pp128/tg128, 12 hilos).
3. **KV en f32:** f16/q8/q4 están diseñados pero no implementados; bloquean 32k/128k en 8B/4B.
4. **Sin `last-logits` en CPU:** un prompt de 32k reserva `contexto × vocab × 4 B`.
5. **Sin Flash Attention:** la atención materializa scores O(n²); la fusión actual vale hasta 128 tokens.
6. **Sin mmap, offload ni backend auto:** el contexto por defecto es 512 y no hay preflight de memoria.
7. **Mamba-3 OpenCL:** solo ≤64 tokens; prefill 2048 tarda ~132 s frente a ~40 s de PyTorch.
8. **NEO:** el último runtime para Gen9.5 es legacy1 24.35; la rama mainline 26.x ya no soporta Gen9.
9. **Deuda documental:** el README aún dice 241 tests; el estado canónico reporta 248–263. `pyproject.toml` va en 0.1.0 y el motor en 0.9.0.

---

## 🎯 Próximos pasos (orden recomendado)

| Sprint | Trabajo | Resultado |
|---|---|---|
| S1 | KV f16 + `last-logits` en CPU | 8B/4B a 32k sin explotar logits |
| S2 | `--context auto` + defaults de carga | Carga normal sin cálculo manual |
| S3 | Flash Attention + KV consciente de SWA | 32k/128k viables y más rápidos |
| S4 | KV paginada + preflight de VRAM | 128k y modelos grandes |
| S5 | mmap + offload por capas | 12B/27B |
| S6 | Gemma 4 | Siguiente arquitectura |
| S7 | Qwen3.5 híbrido SSM/atención | Estado recurrente |

**Campañas inmediatas:** cerrar 32 chunks del 8B; confirmar sostenido del Qwen2.5-7B; implementar el scan SSM en OpenCL para Mamba-3; tiles parciales Q6_K/Q8_0 que no desperdicien 8 carriles; repetir KF-001 (XanMod, +36,6 % decode CPU) en el host UHD 620 actual.

---

## 🧪 Criterios de aceptación

1. **Calidad:** PPL ≤ +1 % frente al mismo GGUF en `llama.cpp`; 32 chunks para promocionar.
2. **Rendimiento:** ≥10 pares para provisional, ≥10 independientes para confirmado; ventana sostenida de 120 s; sin regresión >3 % en centinelas.
3. **Memoria:** sin OOM; `plan` coincide con lo observado; KV y logits declarados.
4. **Backend:** el backend efectivo se registra; un fallback silencioso a CPU invalida la ejecución.
5. **Errores:** un tipo/arquitectura no soportados devuelven `unsupported`, no una conversión silenciosa.
6. **Evidencia:** comando, hash del GGUF, runtime, contexto, KV, hilos y temperatura cuando exista.

---

## 📚 Evidencias y cómo reproducir

**Documentos canónicos:**
- `docs/ESTADO_ACTUAL.md`
- `pendientes.md`
- `inference engine/docs/MODEL_COMPATIBILITY.md`
- `inference engine/docs/ANALISIS_Y_EMPAQUETADO_20261203.md`
- `inference engine/docs/PLAN_MOTOR3_PEQUENOS.md`
- `inference engine/docs/SDD_OPTIMIZACION_DECODE_GEN9.md`
- `workspace/diagnoses/` (evidencias por campaña)

**Comandos:**

```bash
ihengine version
ihengine gpu
ihengine validate --model MODELO.gguf
ihengine kernels  --model MODELO.gguf
ihengine bench    --model MODELO.gguf --backend opencl_gen9 --pp 32 --tg 8 --repeat 3
ihengine perplexity --model MODELO.gguf --context 128 --chunks 32
./build-release/ihengine_tests        # 248/248 en este host
```

---

**Fuentes:** README del motor, `docs/ESTADO_ACTUAL.md`, `pendientes.md`, `MODEL_COMPATIBILITY.md` y evidencias de `workspace/diagnoses/` (2026-12-04). Datos del host: `ihengine gpu` y `ihengine_tests` (248/248).

**intelHD engine** · v0.9.0 · Apache-2.0 · 05/12/2026
