# Compatibilidad de modelos con `ihengine`

Auditoría iniciada 2026-11-30 y **actualizada 2026-12-08** tras P0–P2 y G2/G3
sobre `main` (`d84c0e4`, 917/917 tests sin el GGUF SPM opcional). Comandos
usados: `ihengine validate`, `ihengine inspect` y `ihengine kernels`. Host:
UHD 620 (i5-8265U, `8086:3ea0`), NEO legacy1 24.35.

> Los enlaces a `../workspace/...` solo resuelven en la máquina original
> (`workspace/` no se versiona). La evidencia publicable está en
> [`../../docs/evidence/`](../../docs/evidence/).

## Lo que el motor soporta hoy

| Capa | Soportado |
|---|---|
| Arquitecturas | `llama`, `qwen2`, `qwen3`, `qwen3moe`, `smollm3`, `granitemoe`, `olmoe`, `mixtral` (`llama` + expertos), `gemma3`, `lfm2`, `lfm2moe`, `smallthinker`, `mamba3` (CPU y OpenCL con prompt troceado) |
| Tokenizer | modelos `gpt2` y `llama` (SPM); pre `gpt2`, `llama3`, `smollm`, `qwen2`, `refact/olmo`; SPM con scores, `▁` y byte fallback |
| Tipos GPU | F32, F16, BF16, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, Q5_0, Q5_1, Q4_0, Q4_1 |
| Tipos CPU cuantizada | Q3_K, Q4_K, Q6_K, Q8_0, Q5_0, Q5_1, Q4_0, Q4_1 (sin expandir a f32) |
| Dequant CPU (referencia f32) | F32, F16, BF16, F64, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1; **Q2_K no tiene dequant CPU** |
| Q2_K | GPU: matvec, embedding y expertos; no hay ruta CPU cuantizada ni dequant CPU |
| Expertos MoE en GPU | Q2_K, Q3_K, Q4_K, Q6_K, Q8_0, Q5_0, Q4_0, Q4_1, Q5_1; **Q5_K/F16/BF16 devuelven `unsupported`** |

> Diseño y orden de las arquitecturas pendientes (Gemma 3/4, Qwen3.5,
> Qwen3-Next, DeepSeek): [`PLAN_ARQUITECTURAS_PENDIENTES.md`](PLAN_ARQUITECTURAS_PENDIENTES.md).

## Densos 3B validados en K2200 (2026-12-02)

Tres densos 3B del workspace se ejecutan por OpenCL en la Quadro K2200 con
`IH_OPENCL_HALF_STORAGE=1`:

| Modelo | Tokenizer | Kernels | Greedy CPU=GPU=`llama.cpp` | PPL vs `llama.cpp` |
|---|---:|---:|---:|---:|
| Qwen2.5-3B Q4_K_M | 10/10 | 38/38 | 8/8 | −2,27 % (32 chunks) |
| SmolLM3-3B Q4_K_M | 10/10 | 38/38 | 8/8 | −1,03 % (8 chunks) |
| Hermes-3-Llama-3.2-3B Q4_K_M | 10/10 | 38/38 | 8/8 | +0,50 % (8 chunks) |

Los tres ocupan ~2 GB de VRAM y dan **~11 tok/s prefill / ~2,45 tok/s decode**
en pp32/tg8. El gate `compare-logits` pasa en Hermes; SmolLM3 supera el max abs
estricto (1,34) pero pasa top-1 y KL; Qwen2.5-3B supera el KL estricto (0,0182)
con top-1 12/12 y greedy idéntico. Detalle, comandos y JSON en
[`workspace/diagnoses/engine-3b-dense-20261202/`](../workspace/diagnoses/engine-3b-dense-20261202/).

## Q3_K para 7B en K2200 (2026-12-03)

Q3_K puro (3,12 GiB) cabe y ejecuta en la K2200:

| Prueba | Resultado |
|---|---|
| PPL ctx128/8 | 13,9479 vs 13,9730 de `llama.cpp` (**−0,18 %**) |
| Bench GPU | 2,92 / 1,43 tok/s |
| Bench CPU cuantizada | 5,70 / 0,71 tok/s |
| Greedy CPU vs GPU | 4/4 idénticos |

El Q3_K de prueba se re-cuantizó desde Q4_K (calidad degradada); en producción
debe generarse desde F16. En este host la CPU con Q4_K sigue siendo más rápida
(5,84/3,89). Detalle en
[`Q3_K_7B_GPU_20261203.md`](Q3_K_7B_GPU_20261203.md).

## MoE en K2200 sin subgrupos (2026-12-02)

La K2200 no tiene `cl_khr_subgroups`. Se añadieron kernels de expertos de
respaldo (un work-item por fila) y Granite-3.1-3B-A800M ya ejecuta:

| Prueba | Resultado |
|---|---|
| PPL ctx64/1 | **5,22636** (idéntica a la ruta de subgrupos de la UHD 620) |
| Tokenizer | 10/10 |
| Bench pp32/tg8 | 10,25 / 7,57 tok/s |
| RSS | 2,42 GB |

OLMoE no cabe en los 4 GB de la K2200. Detalle en
[`MOE_SIN_SUBGRUPOS_20261202.md`](MOE_SIN_SUBGRUPOS_20261202.md).

## Densos 7B/8B en CPU cuantizada (2026-12-02)

`--backend cpu --cpu-quantized` mantiene los bloques GGUF y evita la copia
float32. En este host de 15 GB:

| Modelo | PPL ctx128/8 | vs `llama.cpp` | RSS | Prefill/Decode |
|---|---:|---:|---:|---:|
| Qwen2.5-7B Q4_K_M | 5,54337 | 5,5620 (**−0,335 %**) | 4,82 GB | 5,84/3,89 tok/s |
| Llama-3.1-8B Q4_K_M | 4,97192 | 5,0855 (**−2,23 %**) | 5,09 GB | 5,72/3,61 tok/s |

8B pasa además `compare-logits` (top-1 12/12, max abs 0,527, KL 0,00111). En
7B el greedy se separa de `llama.cpp` en el token 4 por un empate cercano, pero
la PPL coincide con el valor histórico de la UHD 620. Detalle en
[`CPU_CUANTIZADA_7B_8B_20261202.md`](CPU_CUANTIZADA_7B_8B_20261202.md).

## Resultado por modelo

| Modelo | Arquitectura | Tokenizer | Bloqueo real | Esfuerzo |
|---|---|---|---|---|
| `SmolLM2-135M` (Q4_K_M/Q8_0/…) | `llama` | `gpt2`/`smollm` | **ninguno**: `validate` válido | — |
| `SmolLM3-3B` | `smollm3` | pre `smaug-bpe` | **soportado** 2026-11-30; NoPE cada 4 capas + alias | hecho |
| `stories260K` | `llama` | SPM `llama` | **soportado** 2026-11-30: tokenizer 10/10 y `run` CPU; la ruta GPU sigue exigiendo pesos cuantizados (este GGUF es F32) | hecho |
| `OLMoE-1B-7B` | `olmoe` | pre `olmo` (10/10) | **soportado:** 64 expertos/top-8, QK-norm completa, RoPE NeoX, sin norm top-k; gate **174/174**, compare-logits pass, PPL +1,64 % vs OpenCL / +4,50 % vs CPU, PP32 18,1 tok/s. **K2200:** no cabe (4,2 GB > 4 GB), error -4 | hecho |
| `Granite-3.1-3B-A800M` | `granitemoe` | pre `refact` (10/10) | **forward GPU + batch + prefill agrupado:** gate 126/126, PP32 22,7 tok/s; perfil MoE provisional (top1 1,00, KL 0,036, PPL +8,31 %) pasa; gate denso no. **K2200:** fallback sin subgrupos, PPL 5,22636 idéntica, 14,07/7,58 tok/s | L |
| `SmallThinker-21B-A3B` | `smallthinker` | pre `qwen2` | **soportado 2026-12-08:** 52 capas, 64/top-6, ReGLU, router pre-atención, NoPE/SWA 1:3 y RoPE NeoX. `chat` CPU/OpenCL coinciden; OpenCL decode 4,60 vs 1,45 tok/s CPU. | hecho |
| `LFM2.5-24B-A2B` | `lfm2moe` | pre `lfm2` | **soportado 2026-12-08:** 40 capas híbridas (30 shortconv + 10 GQA), 2 capas densas + 38 MoE (64/top-4, sigmoid + `exp_probs_b`), RoPE NeoX. PPL 248 tokens: CPU 56,07 / OpenCL 54,20 / llama.cpp 57,55. OpenCL decode 6,37 tok/s. | hecho |
| `Gemma-3-270M/1B/4B` | `gemma3` | SPM `llama` + `default` | **soportado 2026-12-04:** SWA, QK-norm, GeGLU, RoPE NeoX con base local/global y softcap; 270M/1B/4B con PPL equivalente a `llama.cpp` (32 chunks); 4B con ventana sostenida de 120 s | hecho |
| `Gemma-4-E4B` | `gemma4` | SPM `gemma4` | grafo gemma4 (SWA, per-layer embeddings, scales), SPM, BF16/Q5_K | XL |
| `Qwen3.5-0.8B/2B` | `qwen35` | pre `qwen35` | híbrido **SSM/atención** (18 capas SSM + 6 atención), RoPE por secciones | XL |

Errores literales de `validate` para las arquitecturas aún no integradas:

```text
gemma4: architecture 'gemma4' is not supported by the engine; supported:
        [llama, qwen2, qwen3, smollm3, granitemoe, olmoe, mixtral, qwen3moe, gemma3, lfm2, mamba3]
        tokenizer model 'gemma4' is not supported by the engine; supported:
        [gpt2, llama]
qwen35: architecture 'qwen35' is not supported by the engine; supported:
        [llama, qwen2, qwen3, smollm3, granitemoe, olmoe, mixtral, qwen3moe, gemma3, lfm2, mamba3]
        pre-tokenizer 'qwen35' is not supported by the engine (model=qwen35)
```

## Gemma 3 (`gemma3`) — soportado 2026-12-04

Implementado el grafo completo de texto: embeddings escalados por `sqrt(n_embd)`,
SWA (5 capas locales + 1 global), QK-norm por cabeza, RoPE **NeoX** con base
local 10000 y global 1e6, GeGLU (`gelu_pytorch_tanh`), `post_attention_norm`,
`post_ffw_norm`, `output` atado y softcap final. El tokenizer SPM
(`model=llama`, `pre=default`) ya funcionaba sin cambios: **10/10** contra
`llama-tokenize` en 270M, 1B y 4B. `ihengine chat` reconoce la plantilla
`<start_of_turn>` (Gemma 3); el tool calling de esa plantilla no está
implementado.

Gates (Tiny Shakespeare, ctx128; 1 chunk y campañas largas):

| Modelo | Ruta | PPL `ihengine` | PPL `llama.cpp` | Delta | Estado |
|---|---|---:|---:|---:|---|
| Gemma-3-270M Q4_K_M | CPU cuantizada / OpenCL | **34,0129** | 34,0285 | **−0,05 %** | pass |
| Gemma-3-1B Q4_K_M | CPU cuantizada / OpenCL | **18,4259** | 18,2994 | **+0,69 %** | pass |
| Gemma-3-4B Q8_0 | CPU cuantizada / OpenCL | **16,5655** | 16,4005 | **+1,01 %** | límite |
| Gemma-3-4B Q4_K_M | CPU cuantizada / OpenCL | 15,1229 | 14,4530 | **+4,63 %** | 1 chunk ruidoso; 32 chunks **−0,13 %** |

CPU y OpenCL dan el mismo valor en los cuatro casos; en 270M también se
comprobó f32. El +4,63 % del 4B Q4_K_M a 1 chunk era ruido de ese chunk: la
campaña de 32 chunks da **51,8236 vs 51,8889 (−0,13 %)**, dentro del gate.

Campaña larga final: 270M **32 chunks 124,764 vs 127,0338** (−1,79 %); 1B
**32 chunks 86,9782 vs 86,4521** (+0,61 %); 4B **32 chunks 51,8236 vs 51,8889**
(−0,13 %). A ctx1024, donde la ventana SWA de 512 ya actúa, 270M da **100,525
vs 101,0044** (−0,47 %). Ventana sostenida 4B CPU 120 s: prefill **3,225
tok/s**, decode **2,847 tok/s**, deriva −0,22 %/+1,67 %, 10 ventanas y parada
`duration` sin aborto térmico.

Bench pp32/tg8 (`--repeat 2`, UHD 620):

| Modelo | CPU prefill / decode | OpenCL prefill / decode |
|---|---:|---:|
| 270M Q4_K_M | 61,01 / 19,99 tok/s | **156,12 / 20,58 tok/s** |
| 1B Q4_K_M | 12,11 / 3,18 tok/s | **28,67 / 3,47 tok/s** |
| 4B Q4_K_M | 2,92 / 2,74 tok/s | 4,55 / **2,65 tok/s** |

La GPU gana prefill en los tres; en decode solo gana en 270M/1B. En 4B el
decode GPU queda ligeramente peor.

Comandos:

```bash
ihengine validate --model workspace/models/gemma-3-270m-it-Q4_K_M.gguf
ihengine run --model workspace/models/gemma-3-270m-it-Q4_K_M.gguf \
  --backend cpu --cpu-quantized --prompt "Hello" --context 128 --max-new-tokens 8
ihengine perplexity --model workspace/models/gemma-3-270m-it-Q4_K_M.gguf \
  --backend cpu --cpu-quantized --corpus workspace/corpora/tinyshakespeare.txt \
  --context 128 --chunks 32
```

Evidencia local: `workspace/models/gemma-3-270m-it-Q4_K_M.gguf`,
`gemma-3-1b-it-Q4_K_M.gguf`, `gemma-3-4b-it-Q4_K_M.gguf` y
`gemma-3-4b-it-Q8_0.gguf`. Los kernels nuevos (`gelu_mul_f32`, `softcap_f32` y
la máscara SWA) pasan el gate `ihengine kernels` (55/55).

## Qué implica cada bloqueo

### SmolLM3 — implementado 2026-11-30

- Grafo Llama con NoPE en las capas 3, 7, 11, …, 35; implementado con
  `no_rope_layer_step=4` en `ArchitectureSpec`.
- `smaug-bpe` mapeado a `llama3`, con `ignore_merges=false` y `add_bos=false`
  (el GGUF no tiene BOS).
- `validate` válido, tokenizer 10/10, kernels 33/33, logits vs NumPy 2/2
  (9,54e-4), PPL 8,70323 vs 8,7865 (**−0,95 %**) y bench 4,15/3,62 tok/s.
- Evidencia: `workspace/diagnoses/engine-native-smollm3-20261130/`.

### stories260K — hecho 2026-11-30

- Arquitectura llama y 48 tensores F32: `validate` pasa y `run` CPU genera texto
  coherente.
- Tokenizer SPM `llama` implementado: vocab/scores, BPE por score, prefijo `▁`,
  byte fallback `<0xXX>` y decode SPM. Gate **10/10** contra `llama-tokenize`.
- La ruta OpenCL sigue rechazando el GGUF porque todos los tensores son F32 y
  el backend GPU exige pesos cuantizados; no es un bloqueo del tokenizer.
- Evidencia: `workspace/diagnoses/spm-tokenizer-20261130/`.

### OLMoE / Granite MoE — soporte MoE nuevo

- **Granite forward 2026-11-30:** arquitectura, validador y forward GPU
  implementados; `validate` válido y gate 42/42. 32 capas, embd 1536, 24/8 cabezas, FFN 512,
  **40 expertos/top-8**, `embedding_scale=12`, `residual_scale=0.22`,
  `logit_scale=6`. Router `ffn_gate_inp` F32 `[40,1536]`; `gate/up` Q4_K
  `[1536,512,40]`; `down` Q6_K `[512,1536,40]`. El tokenizer `refact` ya está
  (10/10). Evidencia: `workspace/diagnoses/moe-granite-preflight/`.
- Router `ffn_gate_inp` + expertos `ffn_{gate,up,down}_exps` con dimensión
  `n_expert` (OLMoE 64/top-8; Granite 40/top-8).
- Hace falta: matvec del router, softmax/top-k, matvec por experto (o batch de
  expertos), suma ponderada y kernels GPU para el layout 3D.
- OLMoE además usa QK-norm (ya implementada para Qwen3) y `output.weight`
  separado.
- Los pre-tokenizers son alias: `olmo`→gpt2 y `refact`→smollm.

### Gemma 4 — arquitectura distinta

- 42 capas, `head_dim` 512 y una rama SWA con 256, dos bases RoPE.
- `per_layer_model_proj`, `per_layer_token_embd`, `per_layer_proj_norm`,
  `inp_gate`, `layer_output_scale`, `post_attention_norm`, `post_ffw_norm`,
  `post_norm`, `proj`, QK-norm y `rope_freqs`.
- Tokenizer SPM `gemma4`; BF16 y Q5_K ya tienen matvec/embedding OpenCL
  (P2.3), así que el bloqueo es el grafo y el tokenizer, no el tipo.
- No es un alias de llama: es un grafo nuevo y un tokenizer nuevo.

### Qwen3.5 — híbrido SSM/atención

- 24 capas: 18 con `ssm_a`, `ssm_alpha`, `ssm_beta`, `ssm_conv1d`, `ssm_dt`,
  `ssm_norm`, `ssm_out`; 6 con atención (`attn_qkv`, `attn_gate`, q/k norm).
- Requiere kernels de convolución 1D, scan selectivo, gating y RoPE por
  secciones (`rope.dimension_sections=[11,11,10,0]`), más tokenizer `qwen35`.
- Es un proyecto aparte; no se resuelve con un alias.

## Mixtral — soportado 2026-12-02

Mixtral no tiene arquitectura GGUF propia en la mayoría de convertidores: se
carga como `llama` con `llama.expert_count`/`llama.expert_used_count`. El motor
detecta ese caso y usa la ruta MoE genérica:

- `expert_feed_forward_length` opcional (por defecto `feed_forward_length`).
- Router softmax top-k con renorm (`norm_w=true`, como llama.cpp).
- Tensores **apilados** `ffn_gate_exps`/`ffn_up_exps`/`ffn_down_exps` de forma
  `{embd, ff, expertos}` o **un tensor por experto** (`ffn_gate.N.weight`);
  tipos de experto **Q2_K/Q3_K/Q4_K/Q6_K**. Q2_K y Q3_K tienen kernel SG8;
  Q3_K conserva fallback escalar, Q2_K requiere subgrupos de 8 lanes.
- Tokenizer SPM `llama`, RoPE Llama normal.

Validación con `Mixtral-4x1.1B-TinyDolphin` (Q4_K_M, 4 expertos, 22 capas,
2,0 GB), pp32/tg8 en la UHD 620:

| Prueba | ihengine | llama.cpp `6d8a8886f` |
|---|---:|---:|
| PPL ctx128/4 | **20,9767** | 20,9815 |
| Delta | **−0,023 %** | — |
| `kernels` | 60/60 | — |
| Prefill/decode | 16,12 / 8,96 tok/s | — |

La salida es coherente con la plantilla chat del modelo. También se validó el
`teeny-tiny-mixtral` (no entrenado): PPL 74.440 vs 75.396 de llama.cpp, mismo
orden y misma basura, lo que confirma que el grafo no inventa resultados.

**Layouts:** se aceptan tensores apilados (`ffn_gate_exps.weight`) y el formato
legacy por experto (`ffn_gate.0.weight`, TheBloke). El cargador concatena los
expertos en el buffer OpenCL en orden. Probado con el mismo modelo convertido a
ambos layouts: mismos tokens y PPL **20,97671067284763** exacta.

**Q3_K:** el mismo modelo en Q3_K_S da **5,99/4,22 tok/s** (pp32/tg8), kernels
27/27 y PPL **25,4010** vs 25,2557 de llama.cpp (**+0,58 %**, dentro del gate).
El kernel de experto SG8 multiplica ×7 el decode respecto al escalar
(0,60 → 4,22 tok/s). Mixtral 8x7B Q3_K_S real pesa **~20 GB**: no cabe en 22 GB
con el escritorio (17,4 GB libres).

**Q2_K:** soporta `token_embd`, `attn_q` y expertos Q2_K (denso con kernels SG8
y vectorizados, expertos SG8). Mixtral 8x7B Q2_K (**15,6 GB**) **ejecuta** en la
UHD 620: salida `" Paris and"`, RSS **15,4 GB**, bench **0,70/0,93 tok/s**
(pp8/tg4) y 0,24/0,70 a pp32/tg8. El Mixtral pequeño Q2_K da **6,16/4,88
tok/s**, kernels 36/36 y PPL **33,0820** vs 33,2527 de llama.cpp (**−0,51 %**).
Q2_K en expertos exige subgrupos de 8 lanes (UHD 620 sí; K2200 no).

**Límites:** Mixtral 8x7B Q4 (~26 GB) y Q3_K_S (~20 GB) no caben en 22 GB; Q2_K
sí cabe y corre, pero a <1 tok/s. Qwen3-MoE, DeepSeek y shared/group routing
siguen fuera de esta entrega.

## Qwen3-MoE (`qwen3moe`) — soportado 2026-12-03

`general.architecture = qwen3moe`; 48 capas, 128 expertos, top-8, router softmax
con renorm (`norm_w=true`), QK-norm **por cabeza** (`{key_length}`), RoPE NeoX.
`expert_feed_forward_length` (768) se usa para los expertos; el
`feed_forward_length` denso no se usa en este grafo.

Modelo probado: `Qwen3-30B-A3B-Instruct-2507-Q3_K_S` (13,3 GB), UHD 620:

| Prueba | ihengine | llama.cpp `6d8a8886f` |
|---|---:|---:|
| PPL ctx128/4 | **3,35944** | 3,3762 (**−0,50 %**) |
| `kernels` | 27/27 | — |
| bench pp32/tg8 | **3,90 / 2,79 tok/s** | — |
| RSS | 13,2 GB | 13,7 GB |

Cabe en 22 GB y es numéricamente correcto. La variante de expertos Q3_K con
escalas por lane (`IH_Q3K_SHARED`, activa por defecto en SG8) reduce el kernel
experto ~4,2 % y sube el bench ~2–8 % con PPL idéntica; `IH_Q3K_SHARED=0` es el
control. Límites: no hay shared experts ni group routing; Qwen3-Next/Qwen3.5
siguen fuera; decode no interactivo.

## LFM2.5-230M (`lfm2`) — soportado 2026-12-04

`general.architecture = lfm2`; 14 capas con **conv corta causal** y atención
completa alternadas (`head_count_kv = 0` marca las capas conv). Hidden 1024,
FFN 2560, 16 cabezas Q / 8 KV, head_dim 64, vocabulario 65536, embeddings
atados, RoPE **NeoX** con base 1e6 y QK-norm por cabeza. La conv usa
`shortconv.l_cache = 3`: `bcx = in_proj(x)`, `s = b*x`, y
`y[t] = tap0*s[t-2] + tap1*s[t-1] + tap2*s[t]`, con estado rodante por capa;
después `out_proj(c*y)`.

Modelo probado: `LFM2.5-230M-Q4_K_M.gguf` (147 MB, SHA-256
`7bbd90384d3deffe4c646ec9643b212802d32d4ce417c90a1ec9282100650062`), UHD 620:

| Prueba | ihengine | llama.cpp `b1-59b7165` |
|---|---:|---:|
| PPL ctx128/8, tinyshakespeare | **101,557** | 102,221 (**−0,65 %**) |
| `kernels` | **41/41** | — |
| Tokens ("Hello", greedy) | CPU = OpenCL = `[510,859,6217,2712]` | — |
| bench pp32/tg8 | **~122 / ~50 tok/s** | — |
| RSS | 0,15 GB de pesos | — |

Tokenizador: `tokenizer.ggml.pre = lfm2` se mapea a la pre-tokenización Llama 3
con `ignore_merges`; “Hello world” → `[1,36309,2031]`, y el gate
`compare-tokenizer` da **10/10** contra `llama-tokenize`.

**Límites:** solo se validó el 230M denso; LFM2-MoE y LFM3 no están integrados.
La conv está implementada en CPU y OpenCL con el mismo grafo; no hay kernels
vectorizados específicos para ella (0,4 % del device en la traza). El estado de
conv se reinicia por secuencia.

## Mamba-3 MIMO 187M (`mamba3`) — CPU nativo 2026-12-04

`state-spaces/mamba3-mimo-187m` es un Mamba-3 MIMO puro (12 capas, estado 128,
head_dim 64, 24 cabezas, MIMO rank 4, RoPE parcial, chunk 16, contexto 2048).
No hay GGUF publicado y llama.cpp solo tiene un PR abierto (#33432), así que el
repo incluye su propio conversor y backend CPU:

- [`experiments/mamba3/convert_to_gguf.py`](../../experiments/mamba3/convert_to_gguf.py):
  `.bin` BF16 → GGUF F32, tokenizer Llama 3.1 copiado de un GGUF local.
- `ihengine --backend cpu`: scan recurrente MIMO, proyecciones, RoPE parcial,
  Q/K con bias, gated MLP y estado por capa. No hay KV cache.

Modelo probado: `mamba3-mimo-187m-f32.gguf` (722 MB, SHA-256
`dbcd3eba4f18649bff9c386d3c23cb96def16fa543e91010fa140f9ef44160bf`).

| Prueba | ihengine CPU | referencia PyTorch |
|---|---:|---:|
| Logits “Mamba-3 is” | max abs **5,2e-5** | referencia |
| PPL 2048, segunda mitad | **330,037** | 330,030 (**−0,002 %**) |
| `kernels` (operadores) | no aplica (SSM) | — |
| Bench pp32/tg8 | **~16 / ~13 tok/s** | — |
| Generación greedy | `[264,502,955,315,…]` | idéntica |
| OpenCL (6 tokens) | `[264,502,955,315]`, logits max abs **3,4e-5** | — |

State-check de la referencia (prefill completo vs. mitades): max abs **2,29e-5**,
misma argmax. La recuperación de un código a larga distancia dio negativa con
dos formatos de prompt; es un modelo base, no un instruct.

**Límites:** CPU es la ruta completa. OpenCL ejecuta el scan SSM y coincide con
CPU en prompts cortos y troceados; el prompt se parte a `max_batch` (128), así
que ya no existe el límite de 64 tokens. Sigue siendo experimental en contexto
largo (prefill 2048 ~132 s en CPU frente a ~40 s de la referencia PyTorch);
falta optimizar el scan y las proyecciones. El runner de referencia
sigue en [`../../experiments/mamba3/`](../../experiments/mamba3/README.md).

## GPT-OSS-20B (2026-12-08): inspeccionado, no ejecutable

Descargado e inspeccionado con `ihengine inspect`; **no** se declara soportado.
Bloqueos actuales:

- expertos **MXFP4** nativos (no hay matvec/embedding MXFP4);
- tokenizer pre `gpt-4o` (no cubierto por gpt2/llama3/SPM);
- YaRN, attention sinks, biases QKV/experto y SwiGLU OAI con clamp.

No es un ajuste menor: exige kernels MXFP4 y tokenizer nuevos. Orden y gates en
[`PLAN_ARQUITECTURAS_PENDIENTES.md`](PLAN_ARQUITECTURAS_PENDIENTES.md).

## Orden recomendado (plan 2026-11-30)

1. **`ROOF-01` — hecho:** techo de lectura ~28 GB/s; Q4_K/Q6_K/Q8_0 al
   20–26 %. El decode es compute-bound de dequantización.
2. **H4c — hecho y adoptado:** GEMV de decode vectorizado para Q4_K/Q6_K/Q8_0;
   1B **+12,3 %** decode (10 pares) y SmolLM2 **+17,8 %**, IDs/PPL idénticos.
3. **H4d/H4g — hecho y adoptado:** GEMV por subgrupo de 8 lanes con
   `sub_group_reduce_add`, reutilización de cargas en Q6_K y, en Q4_K,
   `dot−minv·Σx`; 1B **+67,7 %** decode (10 pares), SmolLM2 Q6_K **+66,8 %** y
   Q8_0 **+60,1 %**, IDs/PPL idénticos. ROOF (H4d): Q4_K 41,7 %, Q6_K 40,5 %,
   Q8_0 41,0 %. Aún <50 %.
4. **H4h — hecho y adoptado:** tile t8 de Q6_K vectorizado; prefill 1B
   **+14,6 %** (9 pares válidos), decode neutro, gate 38/38. Control
   `--variant q6k-scalar`.
5. **H4i — hecho y adoptado:** tile t8 de Q4_K vectorizado; con `both-vec`
   el prefill 1B **+93,5 %** (10 pares), decode neutro, gate 40/40.
6. **Tokenizer SPM** (stories260K): hecho; 10/10 vs `llama-tokenize`.
7. **MoE Granite-3.1-3B-A800M:** condicionado a acercar los kernels al 50–80 %
   o a demostrar que el coste es aritmético; router, top-k, expertos, suma
   ponderada, NumPy por pieza.
8. **OLMoE:** reutiliza router y kernels; después de Granite.
9. **Aparcado:** Gemma 4, Qwen3.5, MLA/DeepSeek e IQ1–IQ4. Q5_K/F16/BF16 ya
   tienen matvec y embedding GPU (P2.3). Gemma 3 270M/1B está integrada; el 4B
   está validado a 32 chunks y el límite es el decode, no la calidad. Orden en
   [`PLAN_ARQUITECTURAS_PENDIENTES.md`](PLAN_ARQUITECTURAS_PENDIENTES.md).
10. **Tiles parciales Q4_K — hecho y adoptado:** para 2–7 tokens se usa la
    ruta escalar `dot_tile_q4k` en vez del tile de 8 con guards. Prefill pp3
    **−6,6 %** en LFM2 y **−10,2 %** en Llama 1B; gates y PPL sin cambios.

## Nota sobre el banco de tool-calling

El banco de `scripts/tool-calling/` usa `llama-server`, no `ihengine`. Para ese
banco los bloqueos son otros: plantilla de chat con tools y parser del servidor.
SmolLM2/stories/OLMoE no declaran tools; Granite 3.1 y Gemma 4 sí. Eso no
implica que `ihengine` pueda cargarlos: son dos caminos distintos.
