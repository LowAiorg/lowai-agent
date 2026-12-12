# MoE sin subgrupos en la K2200 (2026-12-02)

La K2200 no anuncia `cl_khr_subgroups`. Los kernels de expertos del motor
estaban todos bajo ese `#ifdef`, así que un modelo MoE fallaba con:

```text
error: clCreateKernel(matvec_q4k_expert_batch) failed: OpenCL error -46
```

La ruta OpenCL ya tenía un fallback para los GEMV densos (`decode_vec`), pero no
para MoE.

## Fallback implementado

En `kernels/gen9/llama_ops.cl`:

- `moe_dot_q4k` y `moe_dot_q6k`: producto escalar escalar de una fila de
  experto, bloque a bloque.
- `matvec_q4k_expert_batch` / `matvec_q6k_expert_batch`: ocho lanes por fila,
  con reducción en memoria local y barrera (equivalente al kernel `SG8`).
- `matvec_q4k_expert_tokens` / `matvec_q6k_expert_tokens`: el mismo esquema para
  el prefill agrupado por experto.
- `matvec_q4k/q6k_expert_tokens_multi`: tile de hasta 8 tokens por columna, con
  el bloque de pesos decodificado una sola vez.
- `OpenCLModel` detecta `subgroup_sizes` con 8 lanes. Si no existe:
  - usa los kernels de fallback (8 lanes, `local={8,1}`);
  - desactiva `--moe-intel` (sus kernels asumen subgrupo de 16).

No cambia nada en una GPU Intel: con subgrupos sigue usando los kernels
`SG8`/`t4`/`t8` de siempre.

## Resultado con Granite-3.1-3B-A800M

| Prueba | Resultado |
|---|---|
| `validate` | valid |
| Tokenizer `refact` vs `llama-tokenize` | **10/10** |
| `run` OpenCL | funciona |
| PPL ctx64/1 chunk | **5,22636** |
| PPL histórica del motor (UHD 620, kernels de subgrupo) | **5,226348684** |
| `llama.cpp` (referencia de la campaña anterior) | 4,8250 → **+8,31 %** |
| Bench pp32/tg8 | **14,07 / 7,58 tok/s** |
| RSS | 2,42 GB |

La PPL coincide con la implementación de subgrupos (`5,226348684`) dentro de
1,5e-5, así que el fallback es numéricamente equivalente; la brecha del
+8,31 % frente a `llama.cpp` es la conocida calidad provisional de Granite MoE,
no una regresión del fallback.

El greedy frente a `llama.cpp` se separa en el token 6 (una decisión cercana) y
a partir de ahí la secuencia diverge; la PPL es la medida válida de calidad.

## OLMoE

`OLMoE-1B-7B` no cabe en la K2200: pesa 4,2 GB y la GPU tiene 4,29 GB brutos,
con escritorio, KV y buffers. Falla al asignar buffers:

```text
error: clEnqueueNDRangeKernel(matvec_q4k_expert_batch) failed: OpenCL error -4
```

No es un problema de subgrupos. Necesita una GPU con más VRAM (o una ruta de
offload de capas, que no existe).

## Rendimiento

El fallback usa 8 lanes por fila, reducción en memoria local y reutiliza cada
bloque de pesos para hasta ocho tokens. Da **14,07 tok/s de prefill y 7,58 de
decode** en pp32/tg8, frente a 2,18/2,21 de la primera versión escalar y 22,7
tok/s de la UHD 620. La diferencia que queda es de arquitectura: la K2200 tiene
5 CUs y 4 GB de ancho de banda compartido.

## Reproducir

```bash
export IH_OPENCL_HALF_STORAGE=1
M=../workspace/models/moe/granite-3.1-3b-a800m-instruct-Q4_K_M.gguf

./build/ihengine run --model "$M" --prompt "Hello world" \
  --backend opencl_gen9 --context 32 --max-new-tokens 2

./build/ihengine perplexity --model "$M" --backend opencl_gen9 \
  --corpus ../workspace/corpora/tinyshakespeare.txt --context 64 --chunks 1

./build/ihengine bench --model "$M" --prompt "Hello world" \
  --backend opencl_gen9 --context 64 --pp 32 --tg 8 --repeat 2
```

Evidencia: [`workspace/diagnoses/engine-moe-k2200-20261202/`](../workspace/diagnoses/engine-moe-k2200-20261202/).
