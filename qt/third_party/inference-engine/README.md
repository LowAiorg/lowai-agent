# intelHD engine — motor propio C++17 (M0–M6, Motor 3, G3 y servidor local)

Motor de inferencia propio para la Intel UHD Graphics 620 (Gen9.5), escrito en
**C++17**. Implementa los hitos **M0–M6**, la ruta **Motor 3** (E3-2–E3-6), el
núcleo de **generación completa G3.0–G3.5**, el **batching G2.1–G2.4** y un
**servidor local OpenAI-compatible** (`ihengine serve`) con cliente MCP, del
[`intelHD_IA_SDD_Motor_Propio_Gen9_v0.2.md`](intelHD_IA_SDD_Motor_Propio_Gen9_v0.2.md)
y [`../docs/sdd/SDD-GENERACION-COMPLETA.md`](../docs/sdd/SDD-GENERACION-COMPLETA.md):
contratos y manifiesto, referencia CPU, operadores OpenCL, modelo completo,
timeline/bench, candidato Q6_K tiled y una única sesión de generación para
CPU/OpenCL/híbrido, sin Python en el camino crítico.

## Instalación desde el paquete Ubuntu

El binario se distribuye como `.deb` para Ubuntu 22.04+ (el artefacto de CI se
compila en 22.04; el `.deb` local de `dist/` se compiló en 26.04). ICU y
libstdc++ van estáticos; sólo requiere `libc6`, `libgomp1` y el loader OpenCL.

```bash
sudo apt install ./dist/ihengine_0.11.0-1_amd64.deb
ihengine                 # guía en español con primeros pasos
ihengine version
ihengine gpu
ihengine help run        # ayuda detallada de un comando
man ihengine             # manual instalado por el paquete
```

No se incluyen modelos, pero el binario puede descargarlos por sí mismo:

```bash
ihengine download --list
ihengine download smollm2-135m
ihengine download qwen2.5-3b
```

`download` usa `curl` o `wget` del sistema, reanuda archivos `.part`, verifica
la cabecera GGUF y, si se pasa `--sha256`, el hash completo. El destino por
defecto es `~/.local/share/ihengine/models` (`IH_MODEL_DIR` lo cambia).

```bash
# CPU cuantizada (recomendada para 7B/8B en 15 GB)
ihengine run --model /ruta/modelo.gguf --prompt "Hello" \
  --backend cpu --cpu-quantized --context 128 --max-new-tokens 8

# OpenCL (la K2200 necesita el opt-in de half storage)
IH_OPENCL_HALF_STORAGE=1 ihengine run --model /ruta/modelo.gguf \
  --prompt "Hello" --backend opencl_gen9 --context 128 --max-new-tokens 8
```

Para reconstruir el paquete: `tools/build_deb.sh` (Docker Ubuntu 20.04). El
análisis completo y la matriz de dependencias están en
[`docs/ANALISIS_Y_EMPAQUETADO_20261203.md`](docs/ANALISIS_Y_EMPAQUETADO_20261203.md).
El estado global y el mapa de documentación están en
[`../docs/ESTADO_ACTUAL.md`](../docs/ESTADO_ACTUAL.md) y
[`../docs/INDICE_DOCUMENTACION.md`](../docs/INDICE_DOCUMENTACION.md). La ruta
para pasar de CLI local a motor completo con servidor, scheduler, muestreo y
operación está en
[`../docs/sdd/SDD-GLOBAL-OPENCL.md`](../docs/sdd/SDD-GLOBAL-OPENCL.md); el
detalle de generación está en
[`../docs/sdd/SDD-GENERACION-COMPLETA.md`](../docs/sdd/SDD-GENERACION-COMPLETA.md)
y la paridad con `llama.cpp` en
[`../docs/sdd/ROADMAP_PARIDAD_LLAMACPP.md`](../docs/sdd/ROADMAP_PARIDAD_LLAMACPP.md).

> **Nota sobre `workspace/`:** los enlaces a `../workspace/...` de este README
> solo resuelven en la máquina original; `workspace/` está en `.gitignore` y no
> se versiona. Las fichas publicables están en `../docs/evidence/`.

**Estado:** M0 completo (manifiesto GGUF, arquitectura, tokenizer 10/10, sonda
OpenCL, plan y presupuesto de memoria), M1 completo en C++ (referencia CPU,
logits 19/19, PPL −0,569 %, generación greedy y harness de matvec), **M2**
completo (runtime OpenCL nativo con 32/32 operadores validados contra la
referencia C++ en el 1B, incluidos Q4_K/Q6_K reales, y 27–42 casos por tipo
real en modelos pequeños con Q8_0/Q5_0/Q5_1/Q4_0/Q4_1) y
**M3** completo (modelo Llama
entero en la UHD 620 con pesos Q4_K/Q6_K residentes: logits 19/19, PPL corta
−2,65 % y greedy idéntico a CPU) y **M4** completo (timeline de kernels
OpenCL con dominios host/device separados y harness `bench` sin profiling) y
**M5** con un candidato Q6_K tiled validado, 10 pares nuevos de confirmación y
una ventana sostenida de 300 s. **M6 8B**: el modelo ejecuta en la UHD 620 y
su **prefill queda validado numéricamente** contra un forward NumPy
independiente (16/16 top-1, max abs 2,2e-4). El gate operativo de `llama.cpp`
pasa con `--skip-bos` (17/17, max abs 0,578, KL 0,00165); la única
discrepancia con el helper es su fila BOS (0), que también discrepa del oráculo
NumPy. La **PPL ya valida** hasta 4 chunks: ctx128/4 chunks, 252 tokens
puntuados, **4,55458** frente a **4,6966** de `llama.cpp` (**−3,02 %**, gate
≤+1 % pass); ctx128/2 chunks da 3,62407 vs 3,7255. El sostenido también queda
cerrado: la política térmica (`--thermal-abort-c 92`, `--thermal-cooldown-c 84`,
budget 180 s) y **5/5 parejas** de 180 s dan tiled **2,53× prefill**
(2,10–2,73) y decode **0,997×**, sin abortos ni el colapso de 81–92 °C de la
campaña previa. No es promoción de producción: falta una campaña de 32 chunks.

**Generación G3.0–G3.5 (2026-12-07):** la generación ya no está duplicada por
backend/CLI. `GenerationSession` (`src/generation.*`) ejecuta prefill troceado,
decode con sampler completo, stops por token y por cadena, detokenización
incremental UTF-8, hooks de traza/marcadores, `finish_reason`, `usage` y logits
por paso opt-in; `LlamaCpu::generate`, `OpenCLModel::generate`,
`HybridModel::generate`, `chat`, `agent` y `bench` usan el mismo camino.
Sampler: temperatura, top-p/k, min-p, typical-p, penalizaciones de repetición,
presencia y frecuencia, `logit_bias`, semilla y RNG propio. Añade `logprobs` y
`top_logprobs` sobre la distribución ajustada antes de truncar, y
`--json-schema`/`--grammar` para restringir la salida a un esquema JSON o una
gramática GBNF. `chat` y `agent` renderizan `tokenizer.chat_template` con un subconjunto
Jinja seguro (macros e include/import con directorio acotado) y conservan las
5 familias hardcoded como fallback. En SmolLM2 Q8, CPU
y OpenCL dan los mismos 8 tokens
(`[282,260,1774,30,198,198,57,3543]`), los mismos logprobs y una semilla fija
reproduce la salida. Detalle y límites en
[`../docs/evidence/g3-generation-core-20261207.md`](../docs/evidence/g3-generation-core-20261207.md),
[`../docs/evidence/g3-sampler-stops-20261207.md`](../docs/evidence/g3-sampler-stops-20261207.md),
[`../docs/evidence/g3-logprobs-20261207.md`](../docs/evidence/g3-logprobs-20261207.md),
[`../docs/evidence/g3-json-schema-20261207.md`](../docs/evidence/g3-json-schema-20261207.md),
[`../docs/evidence/g3-chat-template-20261207.md`](../docs/evidence/g3-chat-template-20261207.md)
y [`../docs/evidence/g3-audit-20261208.md`](../docs/evidence/g3-audit-20261208.md)
(auditoría y correcciones).

**Motor 3 (modelos pequeños):** `SmolLM2-135M` ejecuta en la UHD 620 en
Q8_0/Q4_K_M/Q4_0/Q6_K/Q5_1; tokenizer `smollm` 10/10, gate por tipo real
(27–42 casos según el GGUF), logits CPU vs GPU 10/10 y PPL idéntica en cada
cuantización. **E3-4:** Q/K/V y gate/up+SwiGLU se emiten en un solo despacho
cuando comparten cuantización de bloque 32 (Q8_0/Q5_0/Q4_0/Q4_1); en
Q4_K/Q6_K/Q5_K H4a usa el camino separado, que es más rápido en prefill; en SmolLM2 Q8 un prefill de 10 tokens baja de
513 a 393 lanzamientos con logits idénticos. **E3-5:** RMSNorm workgroup
(0,104→0,0055 s) y atención fusionada (3.144→2.664 lanzamientos); en 300 s
sostenidos, 541 vs 443 ventanas y 137,69/25,06 vs 128,63/18,68 tok/s. **E3-6:**
pareado CPU/OpenCL confirmado con 10 bloques: pp 12,865→117,014 tok/s
(+813,3 %) y tg 3,509→22,847 (+550,6 %), calidad pass. Plan en
[`docs/PLAN_MOTOR3_PEQUENOS.md`](docs/PLAN_MOTOR3_PEQUENOS.md).

**Rendimiento promocionado solo con pareado.** La ruta GPU tiene campañas
pareadas: M5 (Q6_K tiled) y E3-6 (SmolLM2 CPU vs OpenCL, 10 bloques,
`confirmed_improvement`). Los tok/s absolutos de humos no se promocionan y
dependen del estado térmico (D57/D58). La referencia CPU es un camino de
corrección: de-cuantiza el modelo 1B a float32 (~5 GB) y usa matmul float32
paralelizado con OpenMP; la PPL de 2 chunks sigue siendo una medida de minutos.

La **CPU cuantizada** (`--backend cpu --cpu-quantized`) mantiene los bloques
Q4_K/Q6_K/Q8_0 en RAM, con kernels AVX2+FMA y OpenMP, y evita la copia float32.
Desde 2026-12-08 usa activaciones **Q8_K** y dot entero AVX2 para Q4_K/Q6_K en
decode y prefill; `IH_CPU_Q4K_FLOAT=1` conserva la ruta float exacta como
control. Ver [`../docs/evidence/cpu-q8k-20261208.md`](../docs/evidence/cpu-q8k-20261208.md).

`ihengine batch-probe` mide el límite superior de batching (una matriz leída una
vez para N tokens). En Qwen2.5-7B Q4_K llega a ~2,26× con 32 tokens; no incluye
KV/atención ni concurrencia. Diseño y siguientes fases:
[`../docs/sdd/G2_BATCHING.md`](../docs/sdd/G2_BATCHING.md) y
[`../docs/evidence/batch-probe-20261208.md`](../docs/evidence/batch-probe-20261208.md).

**LFM2.5-24B-A2B** (`lfm2moe`, 24B totales / 2,45B activos) está soportado:
40 capas híbridas shortconv/GQA, 2 densas y 38 MoE con 64 expertos top-4 y
gating sigmoid. PPL 248 tokens: CPU 56,07 / OpenCL 54,20 / llama.cpp 57,55;
decode OpenCL **6,7–6,84 tok/s** frente a 4,69 en CPU, y **11,7/12,6 tok/s**
con batching N=4/N=8 (tokens idénticos). Detalle:
[`../docs/evidence/lfm2moe-24b-20261208.md`](../docs/evidence/lfm2moe-24b-20261208.md).

**SmallThinker-21B-A3B** (`smallthinker`) también está soportado: 52 capas,
64 expertos top-6, ReGLU, router pre-atención y NoPE/SWA 1:3. En `chat`, CPU y
OpenCL coinciden; OpenCL decode 4,60 tok/s frente a 1,45 en CPU. GPT-OSS-20B
queda bloqueado por MXFP4, tokenizer `gpt-4o`, YaRN, attention sinks y biases.
Detalle:
[`../docs/evidence/smallthinker-21b-20261208.md`](../docs/evidence/smallthinker-21b-20261208.md).

`ihengine serve --model M --port 8080` expone un servidor local
OpenAI-compatible: `/v1/models`, `/v1/chat/completions`, `/v1/completions`,
SSE, `tools`, `response_format` JSON Schema, `usage`, `finish_reason`,
`logprobs`, `n`, embeddings, snapshots de KV por sesión (multi-sesión LRU),
presupuesto de razonamiento, `reasoning_content`, auth Bearer, CORS y límites
básicos. `ihengine mcp` y `agent --mcp-command` añaden herramientas, recursos y
prompts MCP por stdio o HTTP (hasta 16 servidores, con prefijo por servidor).
`--session-dir` persiste los snapshots entre reinicios, opcionalmente cifrados
con `--session-key`, y admite KV paginada.
Probado con SmolLM2, Qwen2.5-3B y LFM2.5. API y límites:
[`docs/OPENAI_SERVER.md`](docs/OPENAI_SERVER.md).

`ihengine batch-run --sequences N` implementa la **G2.1 en CPU** y la **G2.2 en
OpenCL**: comparte pesos y mantiene una KV independiente por secuencia. En
OpenCL, RoPE/KV/atención se ejecutan por token contra la KV de su secuencia y
los kernels SG8 t2/t4 leen cada bloque de pesos una vez; el t4 de Q4_K además
procesa cuatro filas por subgroup. En Qwen2.5-7B el decode agregado pasa de
2,13 a **5,95 tok/s** con 4 secuencias (~2,6×). En CPU sigue siendo
compute-bound y sirve de oráculo de corrección. Evidencia:
[`../docs/evidence/batch-cpu-g2.1-20261208.md`](../docs/evidence/batch-cpu-g2.1-20261208.md)
y
[`../docs/evidence/batch-opencl-g2.2-20261208.md`](../docs/evidence/batch-opencl-g2.2-20261208.md).

`ihengine serve` conecta ese motor al servidor: con `--batch-sequences N`
(hasta 32, por defecto 4) un scheduler continuo mantiene una KV por petición y
comparte cada paso de decode en `forward_batch`. Cubre gramática/JSON
Schema/tools, `logprobs`, stops, prioridad (`x-ih-priority`) y cancelación por
desconexión; además reutiliza el prefijo KV por `x-session-id` (ranura fijada,
prefijo común y regla estricta para shortconv). Medido en UHD 620 (temperatura
0, salidas idénticas al serializado): Llama 3.2 1B Q4_K **2,08×** con 4
peticiones (22,73 vs 10,91 tok/s agregados) y **2,59×** con 8 (28,35 vs 10,96);
Qwen2.5-7B Q4_K **1,94×** con 4 (3,58 vs 1,85). Un chat con JSON Schema junto a
3 completions comparte lote (`max_batch=4`) y baja de 6,96 a 5,61 s. `lfm2moe`
y `smallthinker` entran con reset de shortconv; `mamba3`, `lfm2` denso y
`--kv-paged` siguen fuera. `--batch-sequences 0|1` desactiva el batching.
`/health` expone `batch_sequences`, `prefix_hits`, `prefix_tokens`,
`pinned_sessions`, `cancelled` y contadores de decode. Evidencia:
[`../docs/evidence/serve-batch-scheduler-20261208.md`](../docs/evidence/serve-batch-scheduler-20261208.md)
y D143.

Para prompts largos, `batch-run` avanza el prefill en rondas que respetan
`max_batch`, agrupa tokens contiguos por secuencia y usa SG8 por tiles de 4
tokens. `IH_BATCH_PROGRESS=1` imprime el avance a stderr. Medición de 1024
tokens:
[`../docs/evidence/long-context-1024-20261208.md`](../docs/evidence/long-context-1024-20261208.md).

En OpenCL 7B la **primera** carga tarda ~28,7 s porque incluye el SHA-256 del
GGUF; con la caché de hash la segunda baja a **~3,4 s** (subida GPU ~2,0 s).
`IH_OPENCL_HOST_PTR=1` no mejora en NEO. Detalle:
[`../docs/evidence/opencl-load-20261208.md`](../docs/evidence/opencl-load-20261208.md).
La comparación con la suite SHA-256 de PHC —mismo throughput en un flujo
único, límite de 4 GiB por registro y modo por lotes con semántica distinta—
está en
[`../docs/evidence/sha256-load-20261208/README.md`](../docs/evidence/sha256-load-20261208/README.md).
Es la ruta que permite ejecutar **7B/8B en los 15 GB del host**: Qwen2.5-7B
ocupa 4,82 GB y Llama-3.1-8B 5,09 GB, con ~5,8 tok/s de prefill y ~3,9 de
decode, y PPL
equivalente a `llama.cpp`. Detalle en
[`docs/CPU_CUANTIZADA_7B_8B_20261202.md`](docs/CPU_CUANTIZADA_7B_8B_20261202.md).

La **línea base portable** (2026-12-02) mide `pp128/tg128` con 4/8/12/24 hilos:
el decode satura a 12 hilos (3,36 tok/s en 7B y 2,95 en 8B) mientras el prefill
sigue escalando hasta 24; frente a `llama.cpp` la ruta CPU queda en 0,48–0,52×
en decode y ~0,10–0,15× en prefill. La evidencia incluye topología, afinidad,
frecuencia e ISA. Detalle en
[`docs/BASELINE_PORTABLE_20261202.md`](docs/BASELINE_PORTABLE_20261202.md).

**MoE en la K2200:** al no haber `cl_khr_subgroups`, se añadió un fallback de
expertos con 8 lanes por fila, reducción local y tile de hasta 8 tokens.
Granite-3.1-3B-A800M vuelve a ejecutar con la PPL histórica (`5,22635`) y
~14,1/7,6 tok/s; OLMoE no cabe en 4 GB. Detalle en
[`docs/MOE_SIN_SUBGRUPOS_20261202.md`](docs/MOE_SIN_SUBGRUPOS_20261202.md).

En OpenCL, `batch-run` también acepta MoE: agrupa tokens por experto y reutiliza
sus pesos entre secuencias. Granite-3B pasa de 12,8 a 15,7 tok/s con 2
secuencias, 22,9 con 4 y 25,3 con 8; OLMoE-7B de 11,4 a 13,1, 20,9 y 22,7, con
tokens idénticos a la ejecución secuencial. Para lotes de 1–2 el top-k se
calcula en GPU sin leer el router a host. Evidencia:
[`../docs/evidence/moe-batch-3b-7b-20261208.md`](../docs/evidence/moe-batch-3b-7b-20261208.md).

**Q3_K para 7B:** el motor ya decodifica Q3_K en CPU y GPU. Un Qwen2.5-7B Q3_K
(3,12 GiB) cabe en la K2200 y coincide con `llama.cpp` (−0,18 % PPL), pero rinde
2,92/1,43 tok/s; la CPU cuantizada con Q4_K sigue siendo más rápida. Detalle en
[`docs/Q3_K_7B_GPU_20261203.md`](docs/Q3_K_7B_GPU_20261203.md). El diseño y la
revisión de **offload de capas** están en
[`docs/OFFLOAD_CAPAS_20261203.md`](docs/OFFLOAD_CAPAS_20261203.md). El análisis
global y el empaquetado `.deb` están en
[`docs/ANALISIS_Y_EMPAQUETADO_20261203.md`](docs/ANALISIS_Y_EMPAQUETADO_20261203.md).

El [SDD de optimización de decode en Gen9](docs/SDD_OPTIMIZACION_DECODE_GEN9.md) detalla la campaña de tokens/s, los controles y los criterios de adopción.

## Migración desde el prototipo Python

El prototipo anterior (`intelhd_engine`, numpy/ctypes) se usó para fijar el
modelo, validar el tokenizer y los kernels OpenCL escalares, y localizar la
primera divergencia. Sus evidencias históricas se conservan **sin modificar** en
`workspace/diagnoses/engine-m0/`, `engine-m1/`, `engine-m2/` y `engine-m3/`.

El código Python se ha retirado porque el SDD exige que ningún token, operador,
planificador ni transferencia CPU/GPU dependa de Python. Se conservaron:

- la lógica de referencia, reimplementada en `src/` y contrastada contra una
  fixture generada con el prototipo antes de retirarlo (`tests/fixtures/`);
- los kernels OpenCL C validados, en `kernels/gen9/llama_ops.cl`;
- el helper C++ `tools/ref_logits.cpp` (oráculo llama.cpp, no parte del motor);
- la evidencia JSON histórica.

El adaptador de `ihlab` vive en `src/intelhd_lab/adapters/intelhd_engine.py`
(registrado como `intelhd_engine`) y solo lanza el binario nativo como proceso
separado; no participa en el camino crítico. `tools/ihlab_adapter/` conserva un
lanzador JSON independiente para scripts, ya no es la vía de campañas.

## Qué implementa

| Contrato (SDD §4) | Implementación |
|---|---|
| `ModelReader` | GGUF v2/v3 con metadatos, descriptores, alineación, shards, rangos, solapes y SHA-256 (`src/gguf.*`) |
| `Tokenizer` | BPE byte-level GPT-2/Llama-3 leído del GGUF; pre-tokenizadores gpt2/llama3/smollm con categorías Unicode reales (ICU) (`src/tokenizer.*`) |
| `ExecutionPlan` | Plan congelable con contexto, batch/ubatch, KV, tipos reales y proyección de memoria (`src/plan.*`) |
| `Backend` | Contrato estrecho con `unsupported` explícito; CPU float32, CPU cuantizada (Q3_K/Q4_K/Q6_K/Q8_0/Q5_0/Q5_1/Q4_0/Q4_1) y OpenCL Gen9.5 (`src/cpu.*`, `src/weights.*`, `src/gpu_model.*`) |
| `KVCache` | Caché f32/f16/q8_0/q4_0 con capacidad por capa (SWA ring) y paging/eviction en CPU y OpenCL, límites, reset, lectura por ventana y por bloque (`src/kv_cache.*`) |
| `GenerationSession` | Un único bucle prefill/decode para CPU, OpenCL e híbrido; sampler completo, stops por token/cadena, `start_position`, `finish_reason`, `usage` y logits por paso opt-in (`src/generation.*`) |
| `BatchEngine` | `batch-run` CPU/OpenCL con KV por petición; matmuls agrupados y aislamiento de secuencias (`src/batch_cpu.*`) |
| `BatchScheduler` | Scheduler de `serve`: KV por petición, prefijo por sesión, prioridad, cancelación y lotes SG8/SG16 (`src/batch_scheduler.*`) |
| `Serve` | API OpenAI local con SSE, tools, JSON Schema, embeddings, sesiones y límites (`src/http_server.*`) |
| `MCP` | Cliente stdio y Streamable HTTP: herramientas, recursos y prompts (`src/mcp.*`) |
| `Sampler` | Temperatura, top-p/k, min-p, typical-p, penalizaciones, `logit_bias`, semilla y RNG propio (`src/sampler.*`) |
| `StopController` | Paradas por cadena con retención de prefijos y UTF-8 incremental (`src/stop.*`) |
| `TraceSink` | `null` y JSONL con reloj host monótono declarado (`src/trace.*`) |
| Timeline GPU | `queued/submit/start/end` de cada evento, tiempos host, huecos, copias, resumen por kernel y JSONL (`src/opencl_timeline.*`) |
| Bench | pp/tg con repeticiones, mediana, RSS/PSS, ventana sostenida y cola **sin** profiling (`ihengine bench`) |
| Evidencia | JSON determinista, escritura atómica, hashes, configuración resuelta y errores tipados; `provenance` con `source_sha256`, `binary_sha256`, compilador, host, kernel y PCI del dispositivo |
| GPU | Sonda OpenCL de solo lectura: plataforma, dispositivo, FP16, subgrupos, workgroup, memoria local, PCI/render node (`src/opencl_probe.*`) |
| Backend OpenCL | Contexto/cola con profiling, compilación por configuración con clave de caché, buffers persistentes, eventos y contadores (`src/opencl_runtime.*`) |
| Carga | mmap de shards, SHA-256 con caché por tamaño+mtime (`IH_NO_HASH_CACHE=1` para forzar), upload GPU con `CL_MEM_COPY_HOST_PTR`; `IH_OPENCL_HOST_PTR=1` es un control medido sin ganancia en NEO |
| Operadores M2/E3 | RMSNorm, RMSNorm workgroup, residual, residual+RMSNorm fusionado, bias, matvec F32, RoPE simple/batch/NeoX, KV write, atención causal, atención fusionada scores+softmax+out, softmax, SiLU, matvec Q4_K/Q6_K/Q8_0/Q5_0/Q5_1/Q4_0/Q4_1 y batch/tiled, embedding de esos tipos, QKV y gate/up+SwiGLU fusionados, Flash Attention con softmax online, tiles SG8 t8 y decode SG16 (`src/opencl_ops.*`) |
| Referencia CPU | Llama completo: RMSNorm, Q/K/V, RoPE de pares adyacentes, GQA causal, SwiGLU, logits atados, KV denso |
| De-cuantización | F32/F16/BF16/F64, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K |
| Medición | `matvec` con oráculo escalar `long double`; `perplexity` y `compare-logits` con gates predeclarados |
| Diagnóstico | `--logits-output` (filas de prompt), `--hidden-dump` (embedding y cada capa) y oráculo NumPy `numpy_forward.py` |

## Modelo fijado (inspeccionado, no supuesto)

`workspace/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf`

- SHA-256: `6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83`
- GGUF v3, 147 tensores, 16 capas, `n_embd=2048`, `n_ff=8192`
- Heads: 32 Q / 8 KV, `head_dim=64`, GQA
- Tipos reales: **34 F32, 96 Q4_K, 17 Q6_K** (no es “un solo matvec Q4_K”)
- Q6_K en `token_embd`, `attn_v` y `ffn_down` de las capas 0, 1, 4, 7, 8, 9, 12
  y 15; el resto de proyecciones usa Q4_K.
- **Salida atada**: no existe `output.weight`; los logits usan `token_embd`.
- Tokenizer: `gpt2` + `llama-bpe`, 128.256 tokens, 280.147 merges.

Evidencia: [`../workspace/diagnoses/engine-native-m0/model-manifest.json`](../workspace/diagnoses/engine-native-m0/model-manifest.json).

## Gates reproducidos en C++

### M0 · tokenización

Los 10 prompts fijos de `src/corpus.hpp` coinciden **10/10** con
`llama-tokenize` del build fijado, incluidos acentos, dígitos, emoji, código,
espacios finales y tokens especiales de chat.

Evidencia: [`tokenizer-comparison.json`](../workspace/diagnoses/engine-native-m0/tokenizer-comparison.json).

### M1 · logits

Prompt: `The quick brown fox jumps over the lazy dog. The capital of France is`

| Métrica | Resultado |
|---|---:|
| Filas comparadas (prefill + decode) | 19 |
| Top-1 coincidente | **19/19** |
| Diferencia absoluta máxima | 0,75865 |
| KL media (referencia ‖ motor) | 0,002063 |
| Gate declarado (top-1 ≥ 0,95, max_abs ≤ 1,0, KL ≤ 0,01) | **pass** |

La diferencia residual es la esperada: llama.cpp usa matvec cuantizado; esta
referencia de-cuantiza a float32 y usa bucles escalares.

### M1 · PPL

Tiny Shakespeare (primeros 2.000 caracteres), contexto 128, 2 chunks, 126 tokens
puntuados, mismo BOS por chunk que `llama-perplexity`:

| Implementación | PPL |
|---|---:|
| llama.cpp CPU Q4_K_M | 38,1341 |
| motor C++ float32 | 37,9172 |
| delta | **−0,569 %** |

Gate de aumento ≤ +1,0 % → **pass**. La fixture de de-cuantización Q4_K/Q6_K se
compara contra valores del prototipo (que a su vez coincidió con `gguf-py`), y
el test da error máximo 0 en ambos tipos. Los demás tipos (Q4_0/Q4_1/Q5_0/
Q5_1/Q5_K/Q8_0, F16/BF16/F64) están implementados como referencia, pero solo
Q4_K y Q6_K —los que usa este GGUF— tienen fixture propio; no se extrapola su
corrección a un modelo distinto sin añadir su test.

### M2 · operadores OpenCL

`ihengine kernels --model …` compila la fuente embebida en la UHD 620 y compara
cada operador contra la referencia C++. El gate elige el caso por el **tipo
real** de cada tensor del GGUF (no por un nombre de capa fijo): 1B **32/32**
(Q4_K/Q6_K), Qwen2.5-3B **32/32**, SmolLM2 Q8_0 **27/27**, Q4_K_M **42/42**,
Q4_0 **37/37**, Q6_K **32/32** y Q5_1 **32/32**. Cada tipo presente prueba
matvec simple, batch, batch t8 con 8 y 3 tokens, embedding y, cuando aplica,
QKV/SwiGLU fusionados.

| Operador | Max abs | Tolerancia |
|---|---:|---:|
| `rmsnorm_f32` 4×2048 | 0 | 2e-4 |
| `add_f32` 4096 | 0 | 1e-6 |
| `add_bias_f32` 3×7 (Qwen2) | 0 | 1e-6 |
| `add_rmsnorm_f32` 4×2048 | 0 / 0 | 2e-4 |
| `add_rmsnorm_f32_wg` 4×576 | 0 / 4,77e-07 | 2e-4 |
| `matvec_f32` 513×1000 | 4,96e-05 | 2e-3 |
| `rope_f32` pos 7 / 0 | 2,38e-07 / 0 | 2e-4 / 1e-6 |
| `rope_f32_batch` 4×2×8 | 1,19e-07 | 2e-4 |
| `rope_f32_batch_neox` 3×2×8 (Qwen2) | 1,19e-07 | 2e-4 |
| `kv_write_f32`, atención, softmax | ≤1,19e-07 | 1e-4–1e-6 |
| `attention_fused_f32` 3×2×4, seq 5 | 1,19e-07 | 1e-5 |
| `attention_flash_f32` seq 1…8192, GQA 4/2 | ≤1,64e-07 | 1e-5 |
| `silu_mul_f32` 4093 | 4,77e-07 | 2e-4 |
| `matvec_q4k_f32` real 32×2048 | 9,54e-07 | 5e-3 |
| `matvec_q6k_f32` real 32×2048 | 1,07e-06 | 5e-3 |
| `matvec_q4k_batch` real 8×32×2048 | 1,19e-06 | 5e-3 |
| `matvec_q4k_batch_t8` real 8×32×2048 | 9,54e-07 | 5e-3 |
| `matvec_q4k_batch_t8` real 3×32×2048 (borde) | 7,15e-07 | 5e-3 |
| `matvec_q6k_batch` real 8×32×2048 | 1,04e-06 | 5e-3 |
| `matvec_q6k_batch_t8` real 8×32×2048 | 1,43e-06 | 5e-3 |
| `matvec_q6k_batch_t8` real 3×32×2048 (borde) | 1,43e-06 | 5e-3 |
| `embedding_q6k_f32` real 2×2048 | 0 | 5e-3 |
| `matvec_qkv_q4k_batch_t8` real 8×q32/k16/v16 | 2,62e-06 | 5e-3 |
| `matvec_swiglu_q4k_batch_t8` real 8×32×2048 | 7,75e-07 | 5e-3 |
| `matvec_q8_0_f32` real 32×576 | 1,91e-06 | 5e-3 |
| `matvec_q8_0_batch` real 8×32×576 | 1,91e-06 | 5e-3 |
| `matvec_q8_0_batch_t8` real 8×32×576 | 1,14e-05 | 5e-3 |
| `matvec_q8_0_batch_t8` real 3×32×576 (borde) | 7,63e-06 | 5e-3 |
| `embedding_q8_0_f32` real 2×576 | 0 | 5e-3 |
| `matvec_q5_0_f32` real 32×576 | 2,86e-06 | 5e-3 |
| `matvec_q5_0_batch_t8` real 8×32×576 | 1,05e-05 | 5e-3 |
| `matvec_q5_1_f32` real 32×576 | 7,63e-06 | 5e-3 |
| `matvec_q5_1_batch_t8` real 8×32×576 | 1,53e-05 | 5e-3 |
| `matvec_q4_0_f32` real 32×576 | 4,77e-06 | 5e-3 |
| `matvec_q4_0_batch_t8` real 8×32×576 | 1,05e-05 | 5e-3 |
| `matvec_q4_1_f32` real 32×1536 | 9,54e-06 | 5e-3 |
| `matvec_q4_1_batch_t8` real 8×32×1536 | 3,24e-05 | 5e-3 |
| QKV/SwiGLU Q8_0/Q5_0/Q5_1/Q4_0 fusionados | ≤1,72e-05 | 5e-3 |

Build log vacío, `-DENABLE_FP16`; el tiempo de compilación se registra en la
evidencia (el caché de programas de NEO puede dejarlo en ~1 ms). Los tiempos son diagnóstico
(`enqueue+finish` y evento `start..end`), **no** tok/s. Evidencia:
[`engine-native-m2/`](../workspace/diagnoses/engine-native-m2/).

### M3 · modelo completo en la UHD 620

Límite actual: el batch de prefill asignado es 128 tokens (contexto de KV puede
ser mayor). `run`/`compare-logits`/`perplexity` con `--backend opencl_gen9`
rechazan un prompt mayor con error explícito, nunca lo parten en silencio.

`run --backend opencl_gen9` ejecuta el grafo Llama completo con los bytes
Q4_K/Q6_K del GGUF residentes en la GPU y KV f32 o f16 en buffers de dispositivo.
La composición usa los kernels M2: embedding Q6_K, proyecciones batch, RoPE,
KV write, atención causal, softmax, SwiGLU, residuales y logits atados.

| Gate | Resultado |
|---|---|
| Logits GPU vs llama.cpp CPU, 19 filas | **19/19 top-1**, max abs **0,7587**, KL media **0,00206** → pass |
| Greedy `Hello world` | `[2268, 40]`, igual que CPU y llama.cpp |
| Greedy prompt fox | `[12366, 13, 578, 7160]` = `" Paris. The sun"`, igual que CPU |
| PPL GPU ctx32, 2 chunks | **30,4756** vs llama.cpp **31,3056** (**−2,65 %**) → pass |

La PPL usa 30 tokens puntuados: es un smoke gate, no la campaña 32×512. Los
tiempos de referencia con la variante Q6_K tiled por defecto (Hello: ~0,65 s
prefill, ~1,13 s total; fox: ~2,41 s prefill, ~3,95 s total; PPL ~9,86 s)
**no se promocionan**: la suma de kernels no es aún un timeline correlacionado y
no hay campaña de confirmación. El baseline M4 era ~1,7 / ~8,5 / ~34,2 s. Evidencia:
[`engine-native-m3/`](../workspace/diagnoses/engine-native-m3/).

### M4 · timeline y bench

`ihengine trace` registra los cuatro timestamps de cada evento OpenCL
(`queued`, `submit`, `start`, `end`) y los tiempos host de enqueue/finish. Los
dominios no se restan entre sí; el JSONL y el resumen lo declaran.

| Trial | Lanzamientos | Suma device | Span device | Hueco device | Host request |
|---|---:|---:|---:|---:|---:|
| Hello (3+2 tokens) | 614 | 1,543 s | 1,653 s | 0,111 s | 1,664 s |
| Fox (16+4 tokens) | 1.228 | 7,516 s | 7,986 s | 0,469 s | 7,998 s |

Atribución principal:

| Kernel | Hello | Fox |
|---|---:|---:|
| `matvec_q6k_batch` | 1,227 s (79,5 %) | 6,236 s (83,0 %) |
| `matvec_q4k_batch` | 0,257 s (16,7 %) | 1,156 s (15,4 %) |
| `rmsnorm_f32` | 0,055 s | 0,113 s |
| resto (RoPE/KV/atención/softmax/SiLU/add) | <0,004 s | <0,013 s |

El kernel Q6_K agrupa la proyección de logits atada, `attn_v` y `ffn_down` de
las capas Q6_K. Esto motivó la variante tiled de M5; el baseline se conserva
para comparar.

`ihengine bench` usa una cola sin profiling y admite `--sustain-seconds` para
ventanas continuas con el modelo cargado. pp32/tg8 (3 repeticiones): prefill
**16,12 s** (1,98 tok/s), decode **3,41 s** (2,34 tok/s). pp64/tg8 (1 repetición):
30,26 s (2,11 tok/s) y 3,37 s (2,37 tok/s). **pp128 no terminó en 300 s** y se
abortó: no se reporta como medida. El batch OpenCL actual está limitado a 128
tokens y el camino batch escalar hace pp128 impracticable; es un hallazgo para
M5, no una promoción.

Evidencia: [`engine-native-m4/`](../workspace/diagnoses/engine-native-m4/).

### M5 · candidato Q6_K tiled (exploratorio)

`matvec_q6k_batch_t8` asigna a cada work item una fila y un tile de hasta 8
tokens: decodifica cada bloque Q6_K una vez y reutiliza el peso entre tokens.
Los tokens no múltiplos de 8 y el decode de un token siguen soportados.

Correctitud: M2 **32/32** (gate actual por tipo real), logits **19/19**, PPL **30,4756** sin cambios y
greedy idéntico. Fox (16+4 tokens): suma device **7,516 → 3,215 s**;
`matvec_q6k_batch`+t8 **6,236 → 1,924 s**; Q4_K pasa a ser el 36,3 % restante.
Campaña: 5 pares exploratorios, **10 pares nuevos de confirmación** y una
ventana sostenida de 180 s. En confirmación, prefill **2,09 → 6,93 tok/s**,
ratio pareado mediano **3,31×** (2,83–4,00), decode ratio 1,0007 y RSS −0,01 %.

En sostenido (modelo cargado, pp32/tg8): 180 s baseline 2,55/2,64 y tiled
7,67/2,65; 300 s baseline prefill 2,31 y decode 2,41 con deriva +21,8 %/+12,8 %,
tiled **6,95/2,33** con deriva +6,18 %/+3,16 %. Tiled mantiene ~3× prefill y
degrada menos. No hay sensor de GPU; esas ventanas M5 se ejecutaron antes de
que el motor muestreara temperatura de CPU, así que no se promociona.

Prefill mayor (2026-11-29, una repetición): pp64 baseline 2,135 vs tiled
**6,734 tok/s** (3,15×, decode plano); pp128 tiled **6,834 tok/s**. El baseline
pp128 no terminó en 600 s y no se reporta como medida.

La variante es el modo por defecto; `bench --variant baseline` reproduce el
control.
Evidencia: [`engine-native-m5/`](../workspace/diagnoses/engine-native-m5/) y
[`engine-native-m5-confirm/`](../workspace/diagnoses/engine-native-m5-confirm/).

El Q4_K tiled también pasa el gate numérico, pero a nivel de modelo **empeora**
el prefill (~2,3 tok/s solo; 4,9–5,0 combinado con Q6 tiled frente a 6,75–7,48
solo Q6). Queda como variante experimental (`--variant both-tiled`) y no se
activa por defecto. Evidencia: `engine-native-m5-q4tiled/`.

### M6 · Llama 3.1 8B, prefill validado y confirmación térmica

El 8B Q4_K_M (66 F32 / 193 Q4_K / 33 Q6_K, 4,91 GB de pesos) ejecuta en la UHD
620. Su `token_embd` es Q4_K, así que el motor añade `embedding_q4k_f32`. La
validación numérica se hizo con un forward float32 independiente en NumPy:
**16/16 top-1**, max abs **2,22e-4** y KL ~0 en el prompt fox de 16 tokens. El
motor y NumPy dan ambos 15/16 frente a `llama.cpp`, con la **misma** discrepancia
en la fila BOS: el artefacto está en el helper de `llama.cpp`, no en el motor.
El gate operativo con `--skip-bos` pasa **17/17**, max abs 0,578, KL 0,00165.

La PPL también pasa: ctx128/4 chunks, 252 tokens puntuados, **4,55458** frente a
**4,6966** de `llama.cpp` (**−3,02 %**, gate ≤+1 %); ctx128/2 da 3,62407 vs
3,7255.

En rendimiento, `bench --sustain-seconds` incorpora una **política térmica**
(`--thermal-abort-c`, `--thermal-cooldown-c`, `--thermal-cooldown-timeout-s`) y
registra temperatura por ventana, segundos activos/de pared/cooldown y
`stop_reason`. Con 92/84 °C y 180 s de budget, cinco parejas alternadas dan:

| Pareja | Orden | Baseline pp/tg | Tiled pp/tg | Ratio pp | Ratio tg |
|---:|---|---:|---:|---:|---:|
| 1 | baseline→tiled | 0,389 / 0,460 | 0,819 / 0,391 | 2,10× | 0,852× |
| 2 | tiled→baseline | 0,308 / 0,384 | 0,811 / 0,386 | 2,63× | 1,005× |
| 3 | baseline→tiled | 0,296 / 0,384 | 0,808 / 0,381 | 2,73× | 0,992× |
| 4 | tiled→baseline | 0,342 / 0,402 | 0,844 / 0,403 | 2,47× | 1,002× |
| 5 | baseline→tiled | 0,332 / 0,403 | 0,842 / 0,402 | 2,53× | 0,997× |
| **Mediana** | — | — | — | **2,53×** | **0,997×** |

Las cinco parejas alternan orden, terminan con `stop_reason: duration` (**0
abortos**), consumen 25–60 s de cooldown por run y mantienen el paquete en
84–92 °C. El peor drift de tiled fue +27,2 % prefill / +33,0 % decode, lejos
del +96,9 %/+233 % anterior. q6k-tiled mantiene ~2,53× prefill y el decode es
**neutro**, no una mejora. Calidad tras E3-5: kernels **32/32**, PPL 3,62407 vs
3,7255 y logits default vs `--no-small-opt` max abs **1,84e-4**. E3-5 también
compila en el 8B, pero una sonda pp8/tg2 no muestra ganancia clara (0,691/0,347
vs 0,695/0,340): el 8B está dominado por matvec/ancho de banda.

No se declara soporte de producción: son 5 parejas de 180 s a pp8/tg2, no una
campaña de 32 chunks o 5 minutos, y no hay sensor de GPU. Evidencia:
[`engine-native-m6-8b-thermal-confirm-20261129/`](../workspace/diagnoses/engine-native-m6-8b-thermal-confirm-20261129/),
`engine-native-m6-8b-thermal-20261129/` y `engine-native-m6-preflight/`.

### Motor 3 · modelos pequeños en la HD 620

La ruta small-first ejecuta `SmolLM2-135M` en la UHD 620 con Q8_0, Q4_K_M,
Q4_0, Q6_K y Q5_1. Tokenizer `smollm` 10/10; logits CPU vs GPU 10/10 con max
abs 1,26e-4 (Q8_0), 7,76e-5 (Q4_K_M) y 7,63e-5 (Q4_0); PPL ctx128/2 idéntica
en cada cuantización (33,6191 / 34,2785 / 36,0952). Q5_1 se validó con un
GGUF de laboratorio generado desde el Q8_0 (61 F32, 210 Q5_1, 1 Q8_0):
logits CPU/GPU max abs **1,76e-4**, top-1 igual y PPL **34,2063 = CPU**.
Gates por tipo real: **27/27** (Q8_0), **42/42** (Q4_K_M: Q4_K/Q5_0/Q6_K/Q8_0),
**37/37** (Q4_0: Q4_0/Q4_1/Q8_0), **32/32** (Q6_K) y **32/32** (Q5_1).

`add_rmsnorm_f32` fusiona residual+RMSNorm y E3-4 añade QKV y gate/up+SwiGLU
en un despacho cuando comparten tipo. En SmolLM2 Q8 un prefill de 10 tokens
pasa de 513 a **393** llamadas con logits idénticos. E3-5 añade RMSNorm
workgroup y atención fusionada: la traza baja de 3.144 a **2.664**
lanzamientos, `add_rmsnorm` de 0,104 a **0,0055 s**, y el humo pp32/tg8 da
**131,68/25,61** (default) vs **119,99/17,37** (`--no-small-opt`) vs
**107,13/15,75** (`--no-fusion`) tok/s. En 300 s sostenidos, default hace
**541 ventanas** (137,69/25,06) frente a **443** del control (128,63/18,68),
sin colapso térmico. No es una promoción absoluta: son
medidas de un Dell Latitude 3400 y el estado térmico mueve los tok/s ~6 %;
usar el delta pareado. En
modelos mixtos la fusión QKV cae al camino separado y se reporta en
`backend.fused_qkv_dispatches` (Q4_K_M 16/30 capas, 1B 8/16, Qwen 18/36).
El 1B sigue pasando **32/32** operadores.

También ejecuta **Qwen2.5-3B Q4_K_M**: arquitectura `qwen2`, biases Q/K/V,
RoPE NeoX (ambos con gate propio), tokenizer `qwen2` 10/10, kernels 32/32,
logits CPU/GPU 10/10, PPL 14,7522 vs 16,0146 de `llama.cpp` y bench de humo
2,38/0,94 tok/s en GPU. El gate de logits frente a `llama.cpp` no pasa por la
fila 0/quantización; no se promociona.

**Qwen2.5-7B Q4_K_M** también ejecuta en la UHD 620: `validate` válido,
tokenizer 10/10, kernels 32/32, top-1 13/13 frente a `llama.cpp` y generación
`[2219]`. **El gate de calidad pasa** con 8 chunks (ctx128, 504 tokens):
**5,54338** frente a **5,5620** de `llama.cpp` (**−0,335 %**, gate ≤+1 %). Un
forward float32 independiente en NumPy coincide con el motor **10/10** y
`max_abs` **5,09e-4**, mientras que `llama.cpp` se desvía **1,4562** de ese
mismo oráculo: el +1,73 % de la medida de 2 chunks era una muestra corta y la
diferencia numérica de la ruta cuantizada de `llama.cpp`, no del motor. No es
una promoción de rendimiento ni soporte de producción (falta la confirmación
de 32 chunks). Evidencia:
`../workspace/diagnoses/engine-native-qwen25-7b-quality-20261130/`.

En OpenCL, el 7B Q4_K decode queda **memory-bound**: ~2,46 tok/s con el kernel
SG8 (8,6× sobre `vec`/`scalar`), ~11,8 GB/s de los 18,5 GB/s medidos. Para
7B/8B decode la CPU cuantizada Q8_K es la ruta preferida; la mejora real de
OpenCL exige batching/concurrencia, no otro kernel aislado. Diagnóstico:
[`../docs/evidence/opencl-7b-20261208.md`](../docs/evidence/opencl-7b-20261208.md).

**Qwen3-0.6B y Qwen3-1.7B Q4_K_M** ya cargan en el motor por OpenCL. Se añadió
la arquitectura `qwen3` (GQA 16/8, `head_dim` 128, RoPE NeoX, `output` atado)
con **QK-norm por cabeza** antes de RoPE. `validate` válido, tokenizer 10/10,
kernels **32/32**, logits motor vs oráculo NumPy **2/2** con max abs **4,20e-5**
y PPL ctx128/2 chunks **64,5682** vs 66,4078 de `llama.cpp` (**−2,77 %**).
Rendimiento Qwen3-0.6B en la UHD 620 (pp32/tg8, host idle): **12,5 tok/s
prefill** y **12,8 tok/s decode**; el motor CPU f32 da 1,59/0,92 y `llama.cpp`
CPU 188,2/42,1 (OpenCL 17,9/2,65). Tres optimizaciones subieron el decode desde 0,67 tok/s: quitar el
`clFinish` por kernel, vectorizar `matvec_q6k` (5,6→1,1 ms/llamada) y usar los
kernels t8 solo en prefill. Qwen3-1.7B da 1,71/2,46 tok/s. Qwen3.5 es híbrido
SSM/atención y aún no está soportado. Evidencia:
`../workspace/diagnoses/engine-native-qwen3-20261130/`.

**Gemma 3 270M/1B/4B** carga por CPU f32, CPU cuantizada y OpenCL. La
arquitectura `gemma3` añade SWA (5 capas locales + 1 global), QK-norm por
cabeza, RoPE **NeoX** con base local 10000 y global 1e6, GeGLU
(`gelu_pytorch_tanh`), `post_attention_norm`, `post_ffw_norm`, `output` atado,
embedding × `sqrt(n_embd)` y softcap final; el 4B usa `rope.scaling linear`
factor 8. PPL ctx128: 270M **34,0129** vs 34,0285 de `llama.cpp` (−0,05 %, 1
chunk) y 4B Q8_0 **16,5655** vs 16,4005 (+1,01 %). En campaña de 32 chunks:
270M **−1,79 %**, 1B **+0,61 %**, 4B Q4_K_M **51,8236** vs **51,8889**
(−0,13 %). A ctx1024, 270M **−0,47 %** (SWA activa). Ventana sostenida 4B CPU
120 s: **3,225/2,847 tok/s**, sin aborto térmico. Bench pp32/tg8: 270M
**61,01/19,99 CPU** y **156,12/20,58 OpenCL**; 1B **12,11/3,18** y
**28,67/3,47**; 4B **2,92/2,74** y **4,55/2,65**. CPU y OpenCL coinciden en
PPL. Evidencia: `../workspace/models/gemma-3-*.gguf`.

**SmolLM3-3B Q4_K_M** también carga por OpenCL. La arquitectura `smollm3` es
Llama con **NoPE cada cuatro capas** (3, 7, …, 35); `smaug-bpe` se mapea al
pre-tokenizer `llama3` con `ignore_merges=false` y `add_bos=false`. `validate`
válido, tokenizer 10/10, kernels 33/33, logits vs NumPy 2/2 (max abs 9,54e-4) y
PPL 8,70323 vs 8,7865 (**−0,95 %**). Bench pp32/tg8: **4,15/3,62 tok/s**.
Evidencia: `../workspace/diagnoses/engine-native-smollm3-20261130/`. La tabla
completa de qué falta para cada modelo está en
[`docs/MODEL_COMPATIBILITY.md`](docs/MODEL_COMPATIBILITY.md).

```bash
M=../workspace/models/SmolLM2-135M-Instruct-Q8_0.gguf
./build/ihengine validate --model "$M"
./build/ihengine kernels --model "$M"
./build/ihengine run --model "$M" --backend opencl_gen9 \
  --prompt "Hello world" --context 32 --max-new-tokens 4
# control de fusión dentro del mismo build
./build/ihengine bench --model "$M" --prompt "Hello world" \
  --backend opencl_gen9 --context 128 --pp 32 --tg 8 --repeat 3 --no-fusion
```

El plan, los hitos y los límites están en
[`docs/PLAN_MOTOR3_PEQUENOS.md`](docs/PLAN_MOTOR3_PEQUENOS.md). Evidencia:
[`engine-native-smollm2-20261129/`](../workspace/diagnoses/engine-native-smollm2-20261129/)
y [`engine-native-e3-fusion-20261129/`](../workspace/diagnoses/engine-native-e3-fusion-20261129/).

### Optimización de decode (H1–H3, experimental)

El SDD [`docs/SDD_OPTIMIZACION_DECODE_GEN9.md`](docs/SDD_OPTIMIZACION_DECODE_GEN9.md)
define tres rutas y su protocolo. Estado actual con la baseline de hoy:

- **H1 `--fuse-kv`**: fusiona las escrituras K/V; calidad bit a bit, pero
  re-medido solo **+0,8 % decode** y prefill −1,4 %. Desactivado.
- **H2 `--last-logits`**: proyecta solo la última fila del prompt. Está
  **activado por defecto** (`--full-logits` es el control): diez pares en
  SmolLM2 dan **+19,4 % prefill** (IC95 1,191–1,203), cinco en 1B +30,3 %,
  decode neutro, IDs y fila de logits equivalentes (≤2,9e-5), y una ventana
  válida de 120 s (+20,2 %). El sostenido de 300 s sigue limitado por térmica.
- **H3 `--gpu-greedy`**: selecciona el token en OpenCL; IDs exactos y lectura
  de 4 bytes, pero re-medido **−1,7 % decode**. Experimental.
- `--logits-row-output PATH` escribe la fila usada por el primer token para
  comparar H2 contra el camino completo.
- **H4a**: la fusión t8 QKV/SwiGLU se limita a Q8_0/Q5/Q4 de bloque 32; en
  Q4_K/Q6_K/Q5_K se usa el camino separado. 1B: prefill **+40 %**; Qwen3-0.6B
  **+92 %**; decode y logits sin cambio.
- **H4b**: tile fijo de 8 tokens con acumuladores escalares en
  `matvec_q6k_batch_t8`; el 1B llega a **11,83** tok/s de prefill (+60,9 %
  total) y Qwen3-0.6B a **26,18** (+109 %), con logits idénticos.
- **H4c `--decode-variant vec`**: GEMV de decode vectorizado para
  Q4_K/Q6_K/Q8_0. Diez pares en 1B dieron **+12,3 % decode** (7,09 → 7,97
  tok/s, IC95 1,119–1,129) y cinco en SmolLM2 **+17,8 %**, prefill neutro, IDs y
  PPL idénticos. La variante workgroup-por-fila se rechazó (0,69×/0,74×) y se
  eliminó.
- **H4d `--decode-variant sg` (por defecto)**: un subgrupo de 8 lanes por fila,
  elementos contiguos y `sub_group_reduce_add` sin barriers; Q6_K reutiliza
  `ql`/`qh`. Diez pares en 1B dan **+59,8 % decode** y ocho en SmolLM2 Q6_K
  **+66,8 %**, cinco en Q8_0 **+60,1 %**; gates 37/37 y PPL idéntica.
  **H4g** afina Q4_K (`scale*dot − minv*Σx`) y sube el 1B a **+67,7 %**
  (7,85 → 13,16 tok/s, IC95 1,675–1,679). El control escalar sigue siendo
  `--decode-variant scalar` (`--no-vec-decode`), y `--decode-variant vec`
  reproduce H4c.
- **H4e prefill Q4_K**: el batch Q4_K ya está a ~25 GB/s (87 % del techo), así
  que vectorizarlo da 0,991× y se retira; el tile t8 de Q4_K da 0,828× y sigue
  off; el t8 de Q6_K sigue pagando (1,049×) y se mantiene.
- **H4h prefill Q6_K**: el tile t8 pasa de bucle escalar a `int4`/`float4` con
  los ocho acumuladores; nueve pares válidos dan prefill **12,54 → 14,36
  tok/s** (**1,1459**, IC95 1,145–1,157), decode neutro y gate 38/38.
- **H4i prefill Q4_K**: el tile t8 se vectoriza igual y pasa de 0,828× a
  **1,9525×** frente al t8 escalar. Con `--variant both-vec` (Q4_K + Q6_K) el
  prefill del 1B sube **12,98 → 25,12 tok/s** (**1,9353**, 10 pares, IC95
  1,930–1,940), decode neutro, gate 40/40. Controles `--variant q4k-tiled` y
  `--variant q6k-scalar`.
- **H4n prefill SG8 (2026-12-08)**: con `--decode-variant sg` (default) el
  prefill multi-token no usa los tiles `_batch_t8_vec` de H4i: `run_matmul`
  despacha primero los kernels SG8 por lote, y el 97,5 % del prefill de 76
  tokens estaba en `matvec_q4k_decode_sg8_batch_t4_r4` (65,4 %) y
  `matvec_q6k_decode_sg8_batch_t4_r2` (32,1 %). El nuevo tile
  `matvec_{q4k,q6k}_decode_sg8_batch_t8_r2` procesa **8 tokens × 2 filas** por
  subgroup, decodifica cada bloque de pesos una vez por 8 tokens (antes por 4)
  y conserva 16 acumuladores. En Llama 3.2 1B Q4_K_M (pp128/tg16, 8 pares) el
  prefill pasa de ~31 a ~43 tok/s: mediana **1,3662** (1,3105–1,5182); pp32
  1,3463, pp100 1,3164 (cola t4), Gemma-3-1B 1,0611; decode neutro (1,0310).
  Gate de operadores **61/61** (se corrigió `_decode_sg8`, que no pasaba
  `rows`), tokens greedy idénticos y CTest 1/1. Control
  `IH_PREFILL_SG8_T8=0`. Los tiles `_batch_t8_vec` quedan para
  `--decode-variant vec|scalar`, no para el default.
  Evidencia: [`../docs/evidence/prefill-sg8-t8-20261208.md`](../docs/evidence/prefill-sg8-t8-20261208.md)
  y `docs/DECISIONS.md` D141.
- **H4o decode SG16 (2026-12-08)**: `matvec_q6k_decode_sg16` hace que 16 lanes
  cubran una fila y procesen dos sub-bloques de 32 elementos a la vez, la mitad
  de iteraciones que el SG8. Es el **default** para Q6_K si el dispositivo
  anuncia subgrupo 16 y `cl_intel_required_subgroup_size`; control
  `IH_DECODE_SG16=0`, ancho `IH_DECODE_SG16_WG` (16). Trece pares en Llama 3.2
  1B Q4_K_M dan decode **1,0907** (1,083–1,127; ~10,8 → ~11,8 tok/s), prefill
  neutro; Qwen2.5-7B **1,10** (~2,38 → ~2,6 tok/s), Gemma-3-1B 1,010, SmolLM2
  Q8_0 1,000. Las variantes ILP por sub-bloque dan **0,965** y quedan opt-in
  (`IH_DECODE_SG8_ILP=1`); el SG16 de Q4_K dio 0,785 y se retiró. Gate 64/64,
  tokens greedy idénticos y CTest 1/1.
  Evidencia: [`../docs/evidence/decode-sg16-20261208.md`](../docs/evidence/decode-sg16-20261208.md)
  y `docs/DECISIONS.md` D142.
- **P1 tokenizer SentencePiece**: `tokenizer.ggml.model = llama` con BPE por
  score, prefijo `▁`, byte fallback `<0xXX>` y decode SPM. `stories260K`
  valida y `compare-tokenizer` da **10/10** contra `llama-tokenize`; cubierto
  por `test_spm_tokenizer` en CTest.

El SDD está revisado en su sección 8; H1/H3 no se sostienen con la baseline
actual (cola asíncrona, Q6_K vectorizado, t8 solo en prefill).

**Plan 2026-11-30 (D72–D77):** `ROOF-01`, **H4c**, **H4d** y el **tokenizer
SPM** están hechos. Con subgrupos, decode sube ~60–68 % y los kernels quedan en
**40–42 %** del techo (Q4_K 12,09, Q6_K 11,73, Q8_0 11,89 GB/s) y H4g
suma otro ~5 % pareado en Q4_K. Los tiles t8 de Q4_K y Q6_K, ya vectorizados, suben el prefill del 1B
**~93,5 %** frente al default anterior (de ~13 a ~25 tok/s). Sigue por debajo del 50 %
en decode, así que la vía de kernels continúa antes de MoE; el siguiente
candidato es reutilizar x en memoria local para prefill y probar anchos de
subgrupo/vector en decode. MoE **Granite-3.1-3B-A800M** sigue condicionado;
después OLMoE. Gemma 4, Qwen3.5, más cuantización y Q5_K quedan aparcados.
Detalle en el SDD §9 y en
[`docs/MODEL_COMPATIBILITY.md`](docs/MODEL_COMPATIBILITY.md).

### Rendimiento comparado (CPU / OpenCL / ihengine)

Informe completo: [`docs/RENDIMIENTO_COMPARADO_20261201.md`](docs/RENDIMIENTO_COMPARADO_20261201.md).
Host Xeon E5-2650 v4 + Quadro K2200 (sin `cl_khr_fp16`, con
`IH_OPENCL_HALF_STORAGE=1`): [`docs/RENDIMIENTO_XEON_K2200_20261201.md`](docs/RENDIMIENTO_XEON_K2200_20261201.md).

PPL ctx64/1 chunk: 1B **19,8921** vs llama.cpp OpenCL **19,8906** (+0,008 %);
SmolLM2 Q8 **32,4262** vs **32,4256** (+0,002 %); OLMoE **3,5506** vs **3,4932**
(+1,64 %); Granite **5,2263** vs **5,0423** (+3,65 %). Los densos coinciden con
la ruta OpenCL; en MoE queda una brecha numérica de kernels.

Throughput pp32/tg4: ihengine decodifica **1,4–2,6×** más rápido que llama.cpp
OpenCL (1B 16,69 vs 6,40; SmolLM2 73,04 vs 43,01; OLMoE 11,13 vs 7,90; Granite
17,10 vs 8,52) y el prefill está entre 0,48× y 1,15×. La CPU de llama.cpp es la
más rápida en estos modelos pequeños.

### M1 · generación

`Hello world` → tokens greedy `[2268, 40]` (`"!\n\nI"`), idénticos a llama.cpp
CPU. No se declara tok/s ni ventaja.

Evidencias: [`engine-native-m1/`](../workspace/diagnoses/engine-native-m1/).

## Generación completa (G3.0–G3.2)

`GenerationSession` es el contrato de generación del motor. Recibe un
`GenerationForward` (CPU, OpenCL o híbrido) y no conoce HTTP, `std::cout` ni
OpenCL; los backends conservan su evidencia mediante hooks
(`prefill_start/end`, `decode_forward_start/end`, `token`, `text_delta`,
`generation_end`).

| Capacidad | Estado |
|---|---|
| Prefill troceado por `max_batch` | Sí |
| Prefill token a token para MoE pequeños | Sí (`tokenwise_prefill`) |
| Prefill que empieza en `start_position` (prefijo KV) | Sí |
| Muestreo: `temperature`, `top_p`, `top_k`, `min_p`, `typical_p` | Sí |
| Penalizaciones: repetición, presencia, frecuencia | Sí |
| `logit_bias` y semilla por petición | Sí |
| RNG propio con CDF inversa (sin `std::discrete_distribution`) | Sí |
| Stop por token ID | Sí |
| Stop por cadena (varias, repetible) | Sí; texto de parada excluido |
| Detokenización incremental UTF-8/SPM | Sí |
| `finish_reason` (`length`/`stop`/`tool_calls`) y `usage` | Sí |
| `logprobs` y `top_logprobs` | Sí, pre-truncación; solo si se piden |
| Gramática JSON Schema (`--json-schema`) | Sí en `run`/`chat`; subconjunto documentado |
| Gramática GBNF (`--grammar`) | Sí en `run`/`chat`; reglas, literales, clases, `|`, `*+?`, `{m,n}`, grupos y refs |
| `finish_reason=tool_calls` | Sí en el agente con gramática de tools |
| Plantilla de chat desde GGUF | Sí en `chat`/`agent`; Jinja con macros, include/import seguro y fallback hardcoded |
| Logits por paso | Opt-in (`include_logits`); `top_k` sigue disponible |
| Traza CPU (`TraceEvent`) y marcadores OpenCL | Sí, vía hooks |
| Consumidores | `run`, `chat`, `agent`, `bench` y los tres `generate()` |
| Pendiente | API estable para G1/G2 (G3.6); `n`/`best_of` y política de truncado (G3.5 opcional) |

Las plantillas pueden usar macros e `include`/`import` con
`--chat-template-dir` (rutas relativas, sin `..`, máximo 1 MiB). El agente usa
la misma ruta y conserva el render hardcoded solo para plantillas que no
mencionan tools.

El sampler aplica en orden: `logit_bias` → penalizaciones → temperatura →
`min_p` → `typical_p` → `top_p` → `top_k` → softmax → CDF inversa.
`temperature=0` es `argmax` puro. Las penalizaciones usan la ventana
`repeat_last_n` del historial prompt+generado.

El detalle de fases, aceptación y riesgos está en
[`../docs/sdd/SDD-GENERACION-COMPLETA.md`](../docs/sdd/SDD-GENERACION-COMPLETA.md).
Evidencia:
[`../docs/evidence/g3-generation-core-20261207.md`](../docs/evidence/g3-generation-core-20261207.md)
y [`../docs/evidence/g3-sampler-stops-20261207.md`](../docs/evidence/g3-sampler-stops-20261207.md).

## Compilar

Requisitos: CMake ≥ 3.16, compilador C++17, ICU (`libicu-dev`), y opcionalmente
`ocl-icd-opencl-dev` para la sonda OpenCL. No hay dependencias de Python.

```bash
cd "inference engine"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build -j"$(nproc)"
./build/ihengine version
```

`find_package(OpenCL)` es opcional: sin cabeceras, `ihengine gpu` informa
`unavailable` con motivo y el resto del motor funciona igual.

Las cabeceras de Ubuntu y el driver Intel son piezas distintas; el detalle de
qué se usa en este host está en [`docs/OPENCL_STACK.md`](docs/OPENCL_STACK.md).
Para compilar contra la rama main de Khronos sin tocar `/usr/include/CL`:

```bash
tools/opencl_headers_bootstrap.sh
cmake -S . -B build-opencl-headers -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DOpenCL_INCLUDE_DIR="$HOME/opt/opencl-headers/include"
cmake --build build-opencl-headers -j"$(nproc)"
```

Eso cambia solo las cabeceras de compilación; no actualiza el cargador ni el
driver NEO, y por sí solo no acelera la inferencia.

## Uso

Todas las rutas son relativas a esta carpeta. `--json` imprime el documento
completo; `--output` lo escribe de forma atómica.

```bash
MODEL=../workspace/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf

# M0: manifiesto completo (SHA-256, metadatos, 147 tensores y tipos reales)
./build/ihengine inspect --model "$MODEL" --output /tmp/manifest.json

# M0: gate de arquitectura, tensores y tokenizer
./build/ihengine validate --model "$MODEL"

# Tokenizer: corpus fijo o un prompt
./build/ihengine tokenize --model "$MODEL" --corpus
./build/ihengine tokenize --model "$MODEL" --prompt "Hola" --ids

# M0: gate 10/10 contra llama-tokenize (busca el binario del laboratorio)
./build/ihengine compare-tokenizer --model "$MODEL"

# Sonda OpenCL de solo lectura (no compila kernels ni modifica el ICD)
./build/ihengine gpu

# Plan congelado y proyección de memoria (no medida)
./build/ihengine plan --model "$MODEL" --backend opencl_gen9 --context 512

# M2: compila los kernels en la GPU y valida cada operador contra la referencia
./build/ihengine kernels --model "$MODEL" --repeat 3

# M1: harness numérico y de tiempo sobre un tensor real
./build/ihengine matvec --model "$MODEL" --tensor blk.0.ffn_gate.weight --rows 32 \
  --raw-output /tmp/matvec.raw

# M1: generación greedy en CPU float32
./build/ihengine run --model "$MODEL" --prompt "Hello world" \
  --context 32 --max-new-tokens 2 --output /tmp/run.json

# M3: el mismo grafo en la UHD 620 con pesos cuantizados residentes
./build/ihengine run --model "$MODEL" --prompt "Hello world" --backend opencl_gen9 \
  --context 32 --max-new-tokens 2 --output /tmp/run-gpu.json

# G3.1/G3.2: muestreo completo, semilla y parada por cadena (repetible)
./build/ihengine run --model "$MODEL" --prompt "Hello" --backend cpu \
  --cpu-quantized --context 128 --max-new-tokens 64 --temperature 0.8 \
  --top-p 0.95 --min-p 0.05 --typical-p 0.95 --repeat-penalty 1.1 \
  --presence-penalty 0.2 --frequency-penalty 0.2 --seed 42 \
  --stop "\nUser:" --stop "###" --logprobs --top-logprobs 3 \
  --output /tmp/run-sampled.json

# M4: timeline de kernels (JSONL + evidencia agregada)
./build/ihengine trace --model "$MODEL" --prompt "Hello world" --context 32 \
  --max-new-tokens 2 --trace-output /tmp/opencl-trace.jsonl \
  --output /tmp/opencl-trace-evidence.json

# M4: bench pp/tg sin profiling (no lanzar dos jobs GPU a la vez)
./build/ihengine bench --model "$MODEL" --prompt "Hello world" --backend opencl_gen9 \
  --context 128 --pp 32 --tg 8 --repeat 3 --output /tmp/bench.json

# E3-4: comparar fusión QKV/SwiGLU contra el mismo build sin fusión
./build/ihengine bench --model "$MODEL" --prompt "Hello world" --backend opencl_gen9 \
  --context 128 --pp 32 --tg 8 --repeat 3 --no-fusion --output /tmp/bench-control.json

# E3-5: aislar RMSNorm workgroup + atención fusionada
./build/ihengine bench --model "$MODEL" --prompt "Hello world" --backend opencl_gen9 \
  --context 128 --pp 32 --tg 8 --repeat 3 --no-small-opt --output /tmp/bench-small-control.json

# M6: ventana sostenida con política térmica (aborto + cooldown total)
./build/ihengine bench --model "$MODEL" --prompt "Hello world" --backend opencl_gen9 \
  --context 128 --pp 8 --tg 2 --sustain-seconds 180 --variant q6k-tiled \
  --thermal-abort-c 92 --thermal-cooldown-c 84 --thermal-cooldown-timeout-s 180 \
  --output /tmp/bench-thermal.json

# M5: ventana sostenida (mantiene el modelo cargado y registra cada ventana)
./build/ihengine bench --model "$MODEL" --prompt "Hello world" --backend opencl_gen9 \
  --context 128 --pp 32 --tg 8 --sustain-seconds 180 --variant q6k-tiled \
  --output /tmp/bench-sustain.json

# M5: comparar control y candidato Q6_K tiled (en serie, nunca a la vez)
./build/ihengine bench --model "$MODEL" --prompt "Hello world" --backend opencl_gen9 \
  --pp 32 --tg 8 --repeat 1 --variant baseline --output /tmp/bench-base.json
./build/ihengine bench --model "$MODEL" --prompt "Hello world" --backend opencl_gen9 \
  --pp 32 --tg 8 --repeat 1 --variant q6k-tiled --output /tmp/bench-tiled.json

# Línea base CPU reproducible + barrido de hilos (7B/8B, pp128/tg128, 4/8/12/24)
# Rondas intercaladas con orden rotado; escribe evidencia JSON y summary.md.
tools/baseline_sweep.sh

# La misma medición con un solo valor: IH_CPU_THREADS=N no cambia la CLI.
IH_CPU_THREADS=12 ./build/ihengine bench --model "$MODEL" --prompt "Hello world" \
  --backend cpu --cpu-quantized --context 256 --pp 128 --tg 128 --repeat 3 \
  --output /tmp/bench-cpu-t12.json

# Los pesos se mapean con mmap; IH_NO_MMAP=1 fuerza el camino con copia.
IH_NO_MMAP=1 ./build/ihengine run --model "$MODEL" --backend cpu --cpu-quantized \
  --prompt "Hello world" --context 128 --max-new-tokens 1

# La evidencia `bench` registra topología, afinidad, frecuencia, ISA, hilos
# efectivos y hashes de binario/GGUF en `provenance.hardware`.

# M1: PPL con la definición de llama-perplexity
./build/ihengine perplexity --model "$MODEL" --corpus ../workspace/corpora/tinyshakespeare.txt \
  --context 128 --chunks 2 --reference-ppl 38.1341

# M1/M3: comparación de logits contra tools/ref_logits
./build/ihengine compare-logits --model "$MODEL" \
  --prompt "The quick brown fox jumps over the lazy dog. The capital of France is" \
  --reference /tmp/opencode/ref_fox --context 128 --steps 4 --top-k 10
# añadir --backend opencl_gen9 para la ruta GPU

# Diagnóstico de una divergencia: logits de prompt y activaciones por etapa.
./build/ihengine run --model "$MODEL" --prompt "Hello world" --backend opencl_gen9 \
  --context 32 --max-new-tokens 0 --logits-output /tmp/opencode/eng.logits.bin \
  --hidden-dump /tmp/opencode/hidden --output /tmp/opencode/run.json

# Traza JSONL por capa/paso (reloj host; sin mezclar relojes GPU)
./build/ihengine run --model "$MODEL" --prompt "Hello world" --context 32 \
  --max-new-tokens 2 --trace-output /tmp/engine-trace.jsonl
```

`trace`/`bench` requieren el backend OpenCL y no sustituyen una campaña
pareada. `bench` rechaza `pp > 128` en GPU porque el batch actual está limitado
a 128 tokens; no parte el prompt en silencio.

### Códigos de salida

`0` éxito · `1` fallo · `2` configuración · `3` no soportado · `4` dispositivo
no disponible. Un modelo válido pero no soportado no se confunde con un
contenedor corrupto, y un fallo de GPU nunca se convierte en un 0 correcto.

## Referencias NumPy y extensiones planificadas

`tools/reference/numpy_reference.py` es una referencia **independiente** de
laboratorio para GGUF, de-cuantización Q4_K/Q6_K, RMSNorm, RoPE, softmax y
atención. No participa en el motor. Se usa cuando un kernel discrepa:

```bash
../.venv/bin/python tools/reference/numpy_reference.py --check-fixtures
./build/ihengine matvec --model "$MODEL" --tensor blk.0.ffn_gate.weight \
  --rows 32 --raw-output /tmp/matvec.raw
../.venv/bin/python tools/reference/numpy_reference.py \
  --model "$MODEL" --tensor blk.0.ffn_gate.weight --rows 32 \
  --compare /tmp/matvec.raw --tolerance 5e-3
```

`tools/reference/numpy_forward.py` añade un forward completo float32 para una
secuencia de tokens y compara el resultado con `ihengine run --logits-output`.
Es el oráculo que cerró el gate del 8B: motor vs NumPy 16/16 top-1, max abs
2,2e-4; la fila BOS de `llama.cpp` discrepa de ambos. También soporta `qwen2`
(prefijo de metadatos, biases Q/K/V, RoPE NeoX y `output.weight` no atado) y
`--llama-logits` compara el oráculo con el helper de `llama.cpp`. Con eso se
cerró el 7B: motor vs NumPy **10/10**, max abs **5,09e-4**, mientras
`llama.cpp` se desvía **1,4562** del mismo oráculo; la PPL de 8 chunks da
**−0,335 %**.

```bash
MODEL_8B=../workspace/models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
../.venv/bin/python tools/reference/numpy_forward.py \
  --model "$MODEL_8B" \
  --tokens 128000,791,4062,14198,39935,35308,927,279,16053,5679,13,578,6864,315,9822,374 \
  --engine-logits /tmp/opencode/eng.logits.bin \
  --output /tmp/opencode/engine-vs-numpy.json
```

La frontera de precisión por tensor, la caché KV cuantizada, la decodificación
especulativa y las referencias NumPy están integradas con gates y dependencias
en [`docs/PLAN_EXTENSIONES.md`](docs/PLAN_EXTENSIONES.md). Resumen:

- **QP-01B:** 1B desde Q8_0 con K-quants válidos. La variante Q6_K gate/up
  también se ejecuta en el motor propio: `validate` OK, logits 19/19 y PPL GPU
  27,7674 vs 28,5399 (−2,71 %); pesa +17,3 %, pero en 5 pares propios da
  **0,81× prefill y 0,341× decode**: rechazado para decode. A 32 chunks: Q4_K_M 39,6858
  PPL / 12,87 tg; Q5_K_M −3,24 % PPL con +13,0 % bytes y −27,0 % tg; Q6_K
  gate/up −1,64 % PPL y +11,0 % pp con +17,3 % bytes y −3,3 % tg. Q3_K gate/up
  ya había fallado el gate (+4,95 % a 8 chunks). Q4_K_M sigue siendo el mejor
  decode; **no se promociona** ni se implementa otro tipo en GPU sin campaña
  pareada. Evidencia: `workspace/diagnoses/quant-pareto-1b-20261128/`.
- **QP-01 SmolLM2:** piloto adicional Q8_0/Q5_0/Q4_0; su `n_embd=576` no admite
  K-quants y el Q4_0 requantizado da PPL 40,03 frente a 37,24 del control
  limpio. Evidencia: `workspace/diagnoses/quant-pareto-20261128/`.
- **KVQ-01:** largo contexto en llama.cpp CPU: a 8192, f16 PPL 26,5358,
  q8_0 26,5611 (+0,10 %) y q4_0 27,0766 (+2,04 %). Los tiempos de pared/RSS del
  piloto pueden incluir carga del host y no se usan para promocionar velocidad.
  El motor propio implementa f32/f16/q8_0/q4_0 en CPU y OpenCL. q8_0
  mantiene la PPL; q4_0 es experimental. Evidencia:
  `workspace/diagnoses/kvq-20261128/long/kvq-summary.json`.
- **SPEC-01:** MTP no aplica al 1B (sin cabeza MTP); `ngram-simple` es aceptado
  por el build, pero no se midió aceptación/TG. El motor propio no implementa
  especulación. Evidencia: `workspace/diagnoses/spec-20261128/`.
- **REF-01:** referencia NumPy conectada a `matvec --raw-output`; Q4_K/Q6_K
  reproducen las fixtures con max_abs 0 y un matvec real coincide a 7,75e-07.

## Presupuesto de memoria

`plan` calcula `weights_bytes`, `kv_bytes_total`, `logits_bytes` y
`activations_bytes` a partir de los descriptores y dtypes declarados. El campo
`measured` es siempre `false`: no es PSS/RSS ni VRAM. La GPU integrada comparte
RAM; el plan no suma memoria “global” y “host” como si fueran independientes.

## Estructura

```text
src/                 motor C++17
  gguf.*             lector/validador GGUF y manifiesto
  tokenizer.*        BPE byte-level + pre-tokenizadores llama3/gpt2
  architecture.*     resolución Llama y validación del set de tensores
  plan.*             plan congelable y proyección de memoria
  generation.*       sesión única de prefill/decode, stops, hooks y logits opt-in
  sampler.*          sampler completo, penalizaciones, bias y RNG propio
  stop.*             stops por cadena y UTF-8 incremental
  json_schema.*      gramática JSON Schema para salida estructurada
  gbnf.*             gramática GBNF (reglas, derivadas de Brzozowski)
  chat_template.*    render de tokenizer.chat_template (Jinja seguro) y fallback
  kv_cache.*         caché densa de referencia
  cpu.*              forward Llama float32 y generación greedy
  weights.*          carga/de-cuantización y matvec/matmul
  dequant.*          de-cuantización de referencia
  opencl_probe.*     sonda OpenCL de solo lectura
  opencl_runtime.*   contexto/cola, build, buffers, eventos y contadores
  opencl_ops.*       gate numérico M2 de operadores en la UHD 620
  gpu_model.*        grafo Llama completo en OpenCL (M3)
  opencl_timeline.*  timeline M4, agregados y JSONL
  reference.*        proceso llama-tokenize y comparación de logits
  trace.*            JSONL host
  json.*             JSON mínimo determinista
  http_server.*      servidor HTTP/SSE local
  mcp.*              cliente MCP stdio y Streamable HTTP
  session_crypto.*   snapshots cifrados (ChaCha20-Poly1305 + PBKDF2)
  batch_cpu.*        batch CPU con KV por petición (G2.1)
  batch_scheduler.*  scheduler continuo para `serve` (G2.3/G2.4)
  hybrid_model.*     split persistente GPU/CPU
  model_download.*   descargador de GGUF (catálogo, HF, URL)
  mapped_file.*      mmap y vistas sin copia
  cli.*, main.cpp    interfaz `ihengine`
kernels/gen9/        OpenCL C validado; embebido en el binario para M2
tests/               tests C++ y fixtures independientes
tools/               ref_logits, gates nativos, referencia NumPy, registro ihlab y adaptador JSON
docs/                plan de extensiones, plan Motor 3 y compatibilidad de modelos
```

## Tests

```bash
ctest --test-dir build --output-on-failure
# o directamente
./build/ihengine_tests
```

**917/917 checks** en este host (`ihengine_tests`, HEAD `d84c0e4`; el GGUF SPM
opcional se omite con `SKIP`). Cubren: SHA-256, JSON determinista, conversión half, fixture real de
de-cuantización Q4_K/Q6_K, KV f32/f16/q8_0/q4_0 (lectura/escritura/reset/
límites, `read_range`, multi-posición y bloques de 32), KV SWA con ring por
capa, KV paginada con eviction sinks+recent y comparación paged vs lineal,
`GenerationSession` (greedy, chunking, prefill token a token, stop incluido o
excluido, semilla y logits opt-in), sampler (bias, penalizaciones y semilla),
`StopController` (stops multipalabra y UTF-8 incremental), `logprobs` y
`top_logprobs` (log-softmax, penalizaciones y coste opt-in), gramática JSON
Schema (prefijos, `required`, `enum`, arrays y tipos), gramática GBNF
(alternancia, repetición, grupos y recursión), plantilla de chat desde GGUF
(for/if/set, fallback hardcoded y error con Jinja no soportado), GGUF sintético válido y corrupto (magic,
versión, offset desalineado, tipo eliminado, truncado), plan
(contexto inválido/backend inválido y selección de contexto/backend),
tokenizer contra las 10 secuencias de referencia (con y sin BOS y con tokens
especiales), `last-logits` CPU frente a la proyección completa, KV q8 frente a
f32 en un forward real y el descargador (`download`) con catálogo, URL,
directorio por defecto y una descarga HTTP local de extremo a extremo. Los
modelos opcionales se omiten con `SKIP`.

Los tests de tokenizer se omiten con un `SKIP` explícito si el GGUF fijado no
está en `../workspace/models/`; nunca se sustituye por otro modelo. Los gates de
hardware OpenCL se ejecutan aparte con `tools/m2_gate.sh`, `tools/m3_gate.sh` y
`tools/m4_gate.sh` (no se fuerzan en `ctest` para no fallar en hosts sin GPU).

## Relación con `ihlab`

- Reutiliza el GGUF y los binarios de referencia ya registrados en
  `../workspace/models` y `../workspace/builds/.../bin`.
- La evidencia nueva vive en `../workspace/diagnoses/engine-native-m0/` y
  `engine-native-m1/`; no sustituye campañas históricas.
- La medición de tok/s puede ejecutarse con el binario nativo directamente, sin
  intérprete.
- La campaña de integración usa el adaptador registrado `intelhd_engine` y
  `ihengine bench`; el adaptador solo construye argv, lee JSON y verifica el
  backend efectivo. No hay llamadas por token a Python.
- `tools/register_ihlab_engine.py` registra el binario, el hash de fuentes y,
  cuando existe, el commit/dirty de Git. El build solo es `publishable` con el
  árbol limpio; ahora el repositorio está inicializado pero dirty.
- Humo verificado: `configs/line4-engine-smoke.yaml`, campaña
  `cmp-93312a43ccc336eb`, 2/2 ejecuciones válidas (pp8/tg2, OpenCL). No es una
  campaña de rendimiento.
- El último build registrado en ihlab es `0.8.0`:
  `build-d00c188d570021afac0db9d87133625b` (fuente `0db3f047…`), registrado
  tras la cola asíncrona, Qwen3 y el provenance de build. La campaña E3-6
  `cmp-42cacdb104144c10` (build anterior `07c9…`) dio **40/40 válidas** con
  `confirmed_improvement` y queda como histórico. El build nuevo aún no tiene
  campaña pareada propia, así que
  los configs siguen apuntando al último build confirmado. Sigue siendo
  `publishable: false` (árbol dirty).

## Procedencia y licencias

- El código del motor se distribuye bajo **Apache-2.0** (ver `LICENSE` en la
  raíz del repositorio).

- Constantes de cuantización, fórmulas de de-cuantización y pre-tokenizado
  contrastadas con `llama.cpp`/`ggml` y `gguf-py` en el commit fijado
  `6d8a8886fa44a4a404c58ace93052ea680193981` (MIT). El motor no copia los
  kernels ni el scheduler de llama.cpp.
- La clasificación Unicode usa ICU (`libicu`, licencia Unicode/ICU); no se
  copió una tabla de categorías.
- El GGUF de prueba es Llama 3.2 1B Instruct (Llama 3.2 Community License) y se
  usa solo localmente; el repositorio no redistribuye pesos.
- La licencia del motor es **Apache-2.0** desde el 2026-12-03 (ver `LICENSE`).

## Siguiente hito (2026-12-08)

El motor ya está en `ihengine 0.11.0` con trabajo posterior en `main`
(`d84c0e4`). Cerrado en esta etapa:

1. **G3.0–G3.5:** `GenerationSession` única, sampler completo, stops,
   `logprobs`, JSON Schema/GBNF y plantilla desde GGUF; CPU y OpenCL coinciden.
2. **G2.1–G2.4:** `batch-run` CPU/OpenCL y scheduler batched en `serve`
   (`--batch-sequences`), con KV por petición, prefijo por sesión, prioridad y
   cancelación por desconexión. Medido: 1B **2,08×/2,59×** (4/8) y 7B
   **1,94×** (4).
3. **Servidor y MCP:** `ihengine serve` (OpenAI, SSE, tools, embeddings,
   sesiones y snapshots cifrados/paginados) y `ihengine mcp` (stdio y
   Streamable HTTP, recursos y prompts).
4. **Kernels:** prefill SG8 t8 (1,37× pareado) y decode SG16 en Q6_K (1,09×)
   adoptados; gates de operadores 61/61 y 64/64.

Pendiente inmediato:

1. **G2.5/G3.6:** backpressure, mezclar prefill/decode, prefijo KV global y
   exponer la API de generación al servidor.
2. **CPU 7B/8B:** campaña pareada en host idle del dot Q4_K/Q6_K × Q8_K
   (`IH_CPU_Q4K_FLOAT=1` como control).
3. **OpenCL 7B:** el decode está memory-bound (~64 % del ancho de banda); la
   palanca es batching/concurrencia, no un kernel aislado.
4. **Cobertura:** Gemma 4, Qwen3.5, Qwen3-Next/DeepSeek, Phi/Falcon y GPT-OSS
   (este último requiere MXFP4 y tokenizer `gpt-4o`). Orden en
   [`docs/PLAN_ARQUITECTURAS_PENDIENTES.md`](docs/PLAN_ARQUITECTURAS_PENDIENTES.md).
5. **Operación:** backpressure, métricas, límites globales y CI de servicio;
   ver [`../docs/sdd/SDD-GLOBAL-OPENCL.md`](../docs/sdd/SDD-GLOBAL-OPENCL.md).
