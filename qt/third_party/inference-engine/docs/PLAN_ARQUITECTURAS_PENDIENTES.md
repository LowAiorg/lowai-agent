# Plan de integración de arquitecturas pendientes

**Fecha:** 2026-12-04 · **Actualizado:** 2026-12-08 · **Estado:** plan de trabajo;
Gemma 3, LFM2.5-24B-A2B y SmallThinker-21B-A3B ya están integrados. Lo
pendiente es Gemma 4, Qwen3.5, Qwen3-Next/DeepSeek, Phi/Falcon y GPT-OSS.
**Base:** `ihengine 0.11.0` / `main` `d84c0e4` · **Oráculo:** `llama.cpp` master
consultado el 2026-12-04.

Este documento cubre las familias de modelo que **aún no** ejecuta `ihengine`
(y marca como referencia las ya integradas). No sustituye a
[`MODEL_COMPATIBILITY.md`](MODEL_COMPATIBILITY.md): lo amplía con
el diseño, los tensores, los gates y el orden de trabajo. Una arquitectura nueva
no es un alias ni un tipo de cuantización: es otro grafo, otro tokenizer y, a
menudo, otro estado recurrente. Hasta pasar el gate de calidad **no se declara
soportada**.

## 1. Regla de entrada

Ninguna arquitectura se anuncia como soportada por el hecho de que el parser lea
su GGUF. El orden obligatorio es:

1. `inspect` del GGUF real: metadata, tensores, formas, tipos y tokenizer.
2. Tokenizer contra `llama-tokenize` (gate 10/10).
3. Validador de arquitectura y tensores.
4. Forward CPU float32 contra un oráculo independiente (NumPy).
5. Forward GPU y banco de operadores.
6. Gate de calidad: logits/top-1, PPL y greedy contra `llama.cpp`.
7. Campaña de rendimiento pareada y ventana sostenida, si hay promoción.

Un fallo en un paso se conserva como resultado; no se oculta con un fallback.

## 2. Estado actual verificado

| Familia | Arquitectura GGUF | Estado en `ihengine` | Tokenizer |
|---|---|---|---|
| Llama / Qwen2 / Qwen3 | `llama`, `qwen2`, `qwen3` | Soportadas | `gpt2`, `llama3`, `qwen2`, SPM |
| SmolLM3 | `smollm3` | Soportada | `smaug-bpe` → `llama3` |
| MoE genérico | `granitemoe`, `olmoe`, `mixtral`, `qwen3moe` | Soportadas | `refact`, `olmo`, SPM |
| Gemma 3 | `gemma3` | **Sí** (270M/1B/4B) | `gemma3` (SPM) |
| LFM2.5 | `lfm2`, `lfm2moe` | **Sí** (230M y 24B-A2B) | `lfm2` |
| SmallThinker | `smallthinker` | **Sí** (21B-A3B) | SPM |
| Mamba-3 MIMO | `mamba3` | **Sí** (187M, CPU/OpenCL experimental) | SPM |
| Gemma 4 | `gemma4` | **No** | `gemma4` (pendiente) |
| Qwen3.5 | `qwen35`, `qwen35moe` | **No** | `qwen35` (pendiente) |
| Qwen3-Next | `qwen3next` | **No** | `qwen3next` (pendiente) |
| DeepSeek V2/V3 | `deepseek2`, `deepseek3` | **No** | `deepseek` (pendiente) |
| GPT-OSS | `gpt-oss` | **No** (MXFP4/`gpt-4o`) | `gpt-4o` (pendiente) |

`ihengine inspect --model M --json` ya emite metadata y lista de tensores aunque
la arquitectura no esté soportada (el error se registra en `errors`). Es el
punto de partida para A0.

## 3. Gemma 3 — integrada (referencia para Gemma 4) (`gemma3`)

> **Estado 2026-12-04:** **270M, 1B y 4B integrados** (CPU f32/cuantizada y
> OpenCL), con PPL equivalente a `llama.cpp`: 270M 32 chunks **−1,79 %**, 1B 32
> chunks **+0,61 %**, 4B 32 chunks **−0,13 %**. El 4B pasa además una ventana
> sostenida de 120 s (prefill 3,225 / decode 2,847 tok/s, sin aborto térmico).
> Detalle y comandos en [`MODEL_COMPATIBILITY.md`](MODEL_COMPATIBILITY.md).

Gemma 3 es el pariente más cercano a Llama dentro de las pendientes y comparte
con Gemma 4 varias primitivas. Implementarla primero reduce el riesgo de Gemma 4.

### 3.1 Revisión de la familia (verificada en GGUF Q4_K_M, 2026-12-04)

Datos de metadata real de `unsloth/gemma-3-*-it-GGUF` (Q4_K_M):

| Modelo | Params | Capas | Hidden | Heads/KV | head_dim | FFN | ctx | vocab | Q4_K_M | Q8_0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **270M** | 0,268B | 18 | 640 | 4/1 | 256 | 2048 | 32k | 262.144 | **253 MB** | 292 MB |
| **1B** | 1,000B | 26 | 1152 | 4/1 | 256 | 6912 | 32k | 262.144 | **806 MB** | 1,07 GB |
| **4B** | 3,880B | 34 | 2560 | 8/4 | 256 | 10240 | 131k | 262.208 | **2,49 GB** | 4,13 GB |
| 12B | ~12B | 48 | 3840 | 16/8 | 256 | 15360 | 131k | 262.208 | 7,30 GB | 12,51 GB |
| 27B | ~27B | 62 | 5376 | 32/16 | 128 | 21504 | 131k | 262.208 | 16,55 GB | 28,71 GB |

Los 270M/1B son **text-only** (`Gemma3ForCausalLM`). Los 4B/12B/27B son
multimodales en Hugging Face, pero el GGUF de texto es independiente; el
`mmproj` va aparte y no hace falta para esta integración.

### 3.2 Encaje en el host actual

KV calculada como `2 × capas × cabezas_kv × head_dim × 2 B × contexto`:

| Modelo | KV/token | K2200 4 GB | CPU 15 GB |
|---|---:|---|---|
| 270M | 18.432 B | Sí, incluso ctx 32k (~0,86 GB con Q4) | Sí |
| 1B | 26.624 B | Sí, ctx 32k (~1,68 GB con Q4) | Sí |
| 4B | 139.264 B | **Sí a ctx 4k** (~3,3 GB); 8k justo (~3,8 GB) | Sí |
| 12B | 393.216 B | No | Sí, Q4 + 4k (~8,9 GB) |
| 27B | 507.904 B | No | **No**: Q3 13,4 GB + KV 2,1 GB > 15 GB |

Para el 4B, Q3_K_M (2,10 GB) deja más margen a 8k que Q4_K_M; Q8_0 (4,13 GB)
no cabe en la K2200.

### 3.3 El detalle que cambia la expectativa: el vocabulario

Gemma 3 usa un vocabulario de **262k tokens** y `output` está atado a
`token_embd`. Eso concentra muchos parámetros en la matriz de salida:

| Modelo | `token_embd` | % del total | Bytes/token solo salida (Q4) |
|---|---:|---:|---:|
| 270M | 167,8M | **62,6 %** | ~84 MB |
| 1B | 302,3M | 30,2 % | ~151 MB |
| 4B | 671,3M | 17,3 % | ~336 MB |
| 12B | 1.006,9M | 8,4 % | ~503 MB |
| 27B | 1.409,1M | 5,2 % | ~705 MB |

Con `--last-logits` se evita proyectar todas las filas del prompt, pero el
decode de un token sigue leyendo toda la matriz de salida. Por eso el 270M no
es “4× más rápido” que el 1B por tener 4× menos parámetros: su decode está
dominado por la salida. Como referencia, leyendo todos los pesos una vez por
token, el techo puro a 28 GB/s es ~111 (270M), ~35 (1B), ~11 (4B), ~3,8 (12B) y
~1,7 (27B) tok/s; al 40 % de eficiencia, ~44, ~14, ~4,5, ~1,5 y ~0,7. Son
cotas de lectura, no predicciones.

### 3.4 Recomendación

1. **270M**: bring-up. Tokenizer, parser, validador, forward CPU/GPU y gates en
   minutos. **Hecho:** PPL −0,05 % vs `llama.cpp`.
2. **1B**: primer objetivo real de calidad/rendimiento. Cabe entero con 32k en
   la K2200 y en CPU. **Hecho:** PPL +0,69 % (1 chunk); pendiente 32 chunks.
3. **4B**: el mayor que cabe en la K2200 a 4k. Es el objetivo de promoción; su
   Q4_K_M usa solo Q4_K/Q6_K (sin Q5_0). **Ejecuta**; 1 chunk daba +4,63 %
   (ruido) y la campaña de 32 chunks da **−0,13 %**. Pasa la ventana sostenida
   de 120 s (3,225/2,847 tok/s, sin aborto térmico).
4. **12B/27B**: fuera del objetivo GPU; el 12B puede probarse en CPU, el 27B no
   cabe en 15 GB.

Gemma 3n E2B/E4B **no** son `gemma3`: son `gemma3n`, con per-layer embeddings,
AltUp y MatFormer. Se tratan como familia aparte (ver §6).

### 3.5 Metadata y tensores verificados

En los GGUF reales aparecen:

```text
gemma3.attention.head_count / head_count_kv / key_length / value_length
gemma3.attention.sliding_window        # 512 (270M/1B), 1024 (4B+)
gemma3.attention.layer_norm_rms_epsilon
gemma3.rope.freq_base                  # 1e6 (global); local 1e4 por defecto
gemma3.rope.scaling.{type,factor}      # solo 4B+: linear, 8
```

No aparecen `attention.sliding_window_pattern` ni `rope.freq_base_swa`: el
patrón es **6** (5 capas locales + 1 global) y la base local es 10000 por
defecto. Tampoco hay `rope_freqs.weight` ni `attn_v_norm`.

Por capa (13 tensores): `attn_norm`, `attn_q/k/v`, `attn_output`,
`attn_q_norm`, `attn_k_norm`, `post_attention_norm`, `ffn_norm`,
`ffn_gate/up/down`, `post_ffw_norm`. Globales: `token_embd`, `output_norm`;
`output` no existe (atado).

### 3.6 Notas de implementación

- **Tokenizer:** `tokenizer.ggml.model = llama`, `pre = default`. Hoy
  `normalize_pre` no acepta `default`; hay que mapearlo al camino SPM.
- **Grafo:** embedding × `sqrt(n_embd)`; RMSNorm; QK-norm por cabeza; RoPE con
  base local/global; máscara SWA cada 6 capas; GeGLU
  (`gelu_pytorch_tanh`); `post_attention_norm` y `post_ffw_norm`.
- **Softcap final:** las claves vienen a `null` en estos GGUF; implementarlo
  igualmente (`tanh(logits / softcap) * softcap`) para no romper otras
  variantes.
- **Escala de atención:** `1/sqrt(head_dim)` para 270M/1B/4B; el 27B usa
  `1/sqrt(hidden/heads)`.
- **Kernels nuevos:** máscara SWA, GeGLU y softcap; QK-norm ya existe en la ruta
  Qwen3. No requiere estado recurrente ni expertos.

**Esfuerzo:** **M**. Es el primer objetivo recomendado.

## 4. Gemma 4 (`gemma4`) — el objetivo grande

Variantes por número de capas: E2B (35), E4B (42), 12B (48), 26B-A4B (30),
31B (60). El GGUF del workspace es E4B.

### 4.1 Metadata

Además de las claves densas habituales:

```text
gemma4.embedding_length_per_layer_input
gemma4.attention.sliding_window
gemma4.attention.sliding_window_pattern
gemma4.attention.shared_kv_layers
gemma4.attention.key_length
gemma4.attention.value_length
gemma4.attention.key_length_swa
gemma4.attention.value_length_swa
gemma4.attention.layer_norm_rms_epsilon
gemma4.rope.freq_base
gemma4.rope.freq_base_swa
gemma4.final_logit_softcapping
gemma4.expert_count
gemma4.expert_used_count
gemma4.expert_feed_forward_length   # puede ser array por capa
```

### 4.2 Tensores

Globales:

```text
token_embd.weight            output.weight (opcional/atado)   output_norm.weight
per_layer_token_embd.weight  per_layer_model_proj.weight      per_layer_proj_norm.weight
```

Por capa:

```text
attn_norm            attn_qkv (fusionado, opcional) o attn_q/attn_k/attn_v
attn_output          attn_q_norm          attn_k_norm
post_attention_norm  layer_output_scale (opcional)
rope_freqs (solo capas de atención global)
ffn_norm             ffn_gate/ffn_up/ffn_down
post_ffw_norm
# ruta MoE
ffn_gate_inp.weight  ffn_gate_inp.scale
pre_ffw_norm_2       post_ffw_norm_1     post_ffw_norm_2
ffn_gate_up_exps (fusionado) o ffn_gate_exps + ffn_up_exps
ffn_down_exps
# embeddings por capa
inp_gate             proj                post_norm
```

### 4.3 Grafo

1. Embedding de tokens escalado; se calcula además la entrada por capa con
   `per_layer_token_embd` + `per_layer_model_proj` + RMSNorm + suma.
2. Por capa: RMSNorm → QKV (fusionado o separado) → RMSNorm de Q por cabeza →
   RoPE local/global → RMSNorm de K → **RMSNorm de V** → atención.
3. Atención con ventana deslizante (`SWA`) o completa según el patrón. Las
   últimas `shared_kv_layers` capas reutilizan la KV de una capa anterior del
   mismo tipo SWA; hay que modelar esa fuente de KV, no solo una caché lineal.
4. Gate sigmoide sobre la salida de atención; proyección `attn_output`.
5. `post_attention_norm`, residual; FFN denso (experto compartido) y, si hay
   router, MoE con escala por experto (`ffn_gate_inp.scale`) y suma ponderada.
6. `pre_ffw_norm_2` / `post_ffw_norm_1/2`, residual.
7. Bloque de embeddings por capa: `inp_gate` → GELU → multiplicación por la
   entrada de esa capa → `proj` → `post_norm` → residual.
8. `layer_output_scale` (si existe); norm final; `output`; softcap final.

### 4.4 Dependencias y riesgos

- **KV compartida:** el modelo actual indexa KV por capa; hay que añadir
  `kv_source[layer]` y compartir buffers sin romper `reset`.
- **MoE con experto compartido:** la FFN densa actúa como experto compartido; el
  router usa una escala propia. El MoE actual no cubre ese contrato.
- **BF16 / Q5_K:** el E4B usa estos tipos; desde P2.3 ya hay matvec y embedding
  OpenCL para ambos (F16 nativo con `cl_khr_fp16`, BF16 auxiliar). El riesgo
  restante es el MoE con experto compartido y los tipos de experto, no el
  matvec denso. La K2200 no anuncia FP16; el almacenamiento half no implica
  aritmética half.
- **Tokenizers:** modelo `gemma4` y pre-tokenizer `gemma4`, con reglas propias
  (BOS, tokens de turno y tool response). No es un alias de SPM.
- **No causal en SWA:** E2B/E4B son causales; el resto puede usar atención
  bidireccional solo en capas SWA. El camino de texto debe declarar qué modo usa.

**Esfuerzo:** **XL**. No hay atajo: es un grafo nuevo con estado KV compartido,
embeddings por capa y MoE.

## 5. Qwen3.5 (`qwen35` / `qwen35moe`) — híbrido SSM/atención

### 5.1 Metadata

```text
qwen35.block_count / embedding_length / feed_forward_length / context_length
qwen35.attention.head_count / head_count_kv / key_length / value_length
qwen35.attention.layer_norm_rms_epsilon
qwen35.rope.dimension_sections       # [11, 11, 10, 0]
qwen35.rope.freq_base
qwen35.full_attention_interval       # si no hay attention.recurrent_layers
qwen35.attention.recurrent_layers    # array opcional de capas SSM
qwen35.ssm.conv_kernel
qwen35.ssm.inner_size
qwen35.ssm.state_size
qwen35.ssm.time_step_rank
qwen35.ssm.group_count
```

### 5.2 Tensores

Capas de atención:

```text
attn_norm  attn_qkv (o attn_q/k/v + attn_gate)  attn_output
attn_q_norm  attn_k_norm  post_attention_norm
ffn_gate/ffn_up/ffn_down
```

Capas SSM (gated delta net):

```text
attn_norm  attn_qkv (o attn_qkv_gate + attn_gate)  attn_gate
ssm_conv1d  ssm_dt (bias)  ssm_a
ssm_beta / ssm_alpha  (o ssm_beta_alpha fusionado)
ssm_norm  ssm_out
post_attention_norm
ffn_gate/ffn_up/ffn_down
```

Bloque MTP opcional: `nextn.eh_proj`, `nextn.enorm`, `nextn.hnorm`,
`nextn.embed_tokens`, `nextn.shared_head_head`, `nextn.shared_head_norm`.

### 5.3 Grafo

- Capas SSM: proyección QKV + gate; convolución 1D causal con estado;
  L2-norm de Q/K; `beta = sigmoid(...)`; `alpha = softplus(alpha + dt)`;
  regla delta con estado recurrente; RMSNorm con gate (`ssm_norm`); `ssm_out`.
- Capas de atención: QKV fusionado con gate, QK-norm, RoPE por secciones,
  atención causal, gate sigmoide.
- FFN SwiGLU y `post_attention_norm`.
- MTP: bloque extra de atención densa; no es necesario para el camino base,
  pero hay que reconocerlo y no confundirlo con una capa SSM.

### 5.4 Dependencias y riesgos

- **Estado recurrente:** no es KV. Hace falta un `RecurrentState` por capa
  (convolución + estado delta) con `reset`, avance por token y soporte de
  prefill por lotes. El `KVCache` actual no sirve.
- **Kernels nuevos:** `ssm_conv`, scan/regla delta, L2-norm, softplus, sigmoid,
  RMSNorm con gate, RoPE por secciones.
- **MTP y `qwen35moe`:** el MoE de Qwen3.5 puede incluir shared experts; el
  motor actual no los cubre.
- **Tokenizers:** pre `qwen35`; hay que portar sus reglas de split.

**Esfuerzo:** **XL**. Es el proyecto más grande de la lista: estado recurrente,
kernels nuevos y, en la variante MoE, routing compartido.

## 6. Familias adyacentes

| Familia | Por qué no está | Dependencia |
|---|---|---|
| `qwen3next` | Híbrido SSM + MoE + shared experts / group routing | Requiere Qwen3.5 + extensión MoE |
| `deepseek2` / `deepseek3` | MLA + shared experts + group routing | Extensión MoE y atención MLA |
| `gemma3n` | Per-layer embeddings, AltUp, MatFormer | Gemma 4 y nuevos bloques |
| `phi3` / `phi4` | RoPE parcial/LongRoPE; grafo casi Llama | Cambio pequeño en RoPE |
| `falcon` / `mamba` / `rwkv` | Grafos y estados propios | Proyecto aparte |

## 7. Orden recomendado y gates

| Fase | Trabajo | Gate de salida |
|---|---|---|
| A0 | `inspect` de los GGUF reales; manifest de metadata/tensores | JSON reproducible con hashes |
| A1 | Fixtures GGUF sintéticos pequeños para `gemma3`, `gemma4`, `qwen35` | `validate` sin pánico y con errores claros |
| A2 | Parser de metadata y `ArchitectureSpec` por familia | Valores contrastados con `llama.cpp` |
| A3 | Validador de tensores y `kernel` compatibility | Lista de faltantes/extra explícita |
| A4 | Tokenizer de `gemma3` (después `gemma4` y `qwen35`) | 10/10 contra `llama-tokenize` |
| A5 | Forward CPU float32 + oráculo NumPy | top-1 y `max_abs` declarados |
| A6 | Forward GPU y banco de operadores | Gate por tipo real, no por alias |
| A7 | PPL/top-1/greedy vs `llama.cpp` | PPL ≤ +1 %, greedy idéntico |
| A8 | Rendimiento pareado y sostenido | ≥10 pares y ventana de 120 s |

**Estado 2026-12-04:** A0–A6 hechos para Gemma 3 270M, 1B y 4B con los GGUF
reales (sin fixture sintético todavía). A4: tokenizer **10/10** contra
`llama-tokenize`; chat `<start_of_turn>` verificado. A7: 270M **32 chunks
−1,79 %**, 1B **32 chunks +0,61 %**, 4B **32 chunks −0,13 %**, y 270M a ctx1024
**−0,47 %** (SWA activa). A8: bench pp32/tg8 y ventana sostenida 4B 120 s
(prefill 3,225 / decode 2,847 tok/s, sin aborto). Gemma 4 y Qwen3.5 siguen
pendientes.

**Orden:** Gemma 3 270M (bring-up) → Gemma 3 1B (calidad) → Gemma 3 4B
(promoción) → Gemma 4 E4B → Qwen3.5 0.8B/2B → Qwen3.5 MoE →
Qwen3-Next/DeepSeek. Gemma 3 valida QK-norm, SWA, GeGLU y softcap; Gemma 4
añade KV compartida, embeddings por capa y MoE; Qwen3.5 añade el estado
recurrente.

## 8. Primeras tareas concretas

1. Ejecutar `ihengine inspect --model <gemma4-e4b>.gguf --json` y guardar el
   manifest en `workspace/diagnoses/arch-gemma4/`. Repetir con Qwen3.5. **Hecho
   para Gemma 3** (270M/1B/4B).
2. Crear fixtures sintéticos mínimos (2 capas, vocabulario pequeño) en
   `tests/fixtures/` para probar parser y validador sin pesos reales. Pendiente
   para Gemma 4/Qwen3.5.
3. Implementar `gemma3` completo (metadata, validador, tokenizer, forward CPU). **Hecho.**
4. Reutilizar QK-norm/SWA/softcap de Gemma 3 para Gemma 4. Pendiente.
5. Abrir el diseño de `RecurrentState` antes de tocar Qwen3.5. Pendiente.

## 9. Lo que no se hará

- No mapear `gemma4` o `qwen35` a `llama` para “que cargue”.
- No declarar soporte tras `validate`; hacen falta tokenizer, forward y calidad.
- No añadir kernels GPU sin banco de operadores y referencia NumPy.
- No mezclar en una misma campaña la arquitectura nueva con cambios de driver,
  cuantización o scheduler.
- No promocionar con un smoke: la regla de ≥5 pares exploratorios y ≥10 de
  confirmación sigue vigente.

## 10. Referencias

- `llama.cpp` `src/models/gemma4.cpp`, `gemma3.cpp`, `qwen35.cpp`,
  `qwen3next.cpp`, `deepseek2.cpp` (master 2026-12-04).
- `llama.cpp` `src/llama-arch.cpp`: nombres de metadata y tensores.
- `llama.cpp` `src/llama-vocab.cpp`: tokenizers `gemma4` y `qwen35`.
- Estado interno: [`MODEL_COMPATIBILITY.md`](MODEL_COMPATIBILITY.md),
  [`PLAN_EXTENSIONES.md`](PLAN_EXTENSIONES.md),
  [`SDD_OPTIMIZACION_DECODE_GEN9.md`](SDD_OPTIMIZACION_DECODE_GEN9.md).
