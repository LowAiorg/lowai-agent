# CPU cuantizada: 7B y 8B en 15 GB de RAM (2026-12-02)

El camino CPU histórico (`--backend cpu`) deconvierte todo el modelo a float32.
Eso hace inviables los modelos grandes en este host:

| Modelo | Pesos Q4_K | Copia float32 | RAM del host |
|---|---:|---:|---:|
| Qwen2.5-3B | 1,9 GB | 12,3 GB | cabe con swap |
| Qwen2.5-7B | 4,7 GB | ~28 GB | **no cabe** |
| Llama-3.1-8B | 4,9 GB | ~32 GB | **no cabe** |

La ruta nueva `--cpu-quantized` mantiene los bloques GGUF originales en RAM y
hace los productos escalares directamente sobre Q4_K/Q6_K/Q8_0, sin expandir el
modelo. Los 7B/8B pasan a ocupar **4,8/5,1 GB** y caben sin swap.

## Diseño

- `CpuMatrix` guarda `type`, `rows`, `cols`, `row_bytes` y los bytes GGUF, o un
  `std::vector<float>` para el camino float32. `LlamaCpu` es el mismo grafo para
  ambos; sólo cambia el producto matriz-vector.
- Tipos implementados: **Q3_K, Q4_K, Q6_K, Q8_0, Q5_0, Q5_1, Q4_0, Q4_1**.
- `Q4_K`/`Q6_K`/`Q8_0` tienen kernel AVX2+FMA con detección en runtime
  (`__builtin_cpu_supports("avx2")` y `"fma"`); si no hay AVX2 se usa el camino
  escalar. `IH_CPU_NO_AVX2=1` fuerza el control escalar.
- Las filas se reparten con OpenMP (`-fopenmp`). `IH_CPU_THREADS=N` limita los
  hilos; por defecto usa todos los del host.
- En prefill (varios tokens) cada fila se de-cuantiza una vez a un buffer
  privado del hilo y se reutiliza para todos los tokens; en decode se usa el
  dot directo sobre bloques.
- La embedding y las normas siguen siendo float32; sólo las matrices grandes
  permanecen cuantizadas.

## Uso

```bash
# 7B/8B sin expandir a float32
./build/ihengine run --model ../workspace/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf \
  --backend cpu --cpu-quantized --prompt "Hello world" --context 128 --max-new-tokens 8

./build/ihengine bench --model ../workspace/models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf \
  --backend cpu --cpu-quantized --prompt "Hello world" \
  --context 64 --pp 32 --tg 8 --repeat 3

./build/ihengine perplexity --model ../workspace/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf \
  --backend cpu --cpu-quantized --corpus ../workspace/corpora/tinyshakespeare.txt \
  --context 128 --chunks 8
```

También funciona en `compare-logits --backend cpu --cpu-quantized`.

## Calidad

| Modelo | Prueba | Resultado |
|---|---|---:|
| Qwen2.5-7B / Llama-3.1-8B | Tokenizer vs `llama-tokenize` | **10/10** |
| Qwen2.5-3B | Greedy cuantizada vs f32/GPU | **8/8 idénticos** |
| SmolLM2 Q4_0/Q5_0/Q5_1/Q4_1 | Greedy cuantizada vs f32 | **4/4 idénticos en cada tipo** |
| SmolLM2 Q8_0 | Greedy cuantizada vs f32 | **4/4 idénticos** |

El Q4_1 de prueba se generó desde el Q8_0 de SmolLM2 con
`llama-quantize --allow-requantize ... Q4_1`; los otros tipos ya estaban en el
workspace. Los fixtures sintéticos de `ihengine_tests` cubren los siete tipos.
| Qwen2.5-7B | PPL ctx128/8 chunks | **5,54337** vs 5,5620 de llama.cpp (**−0,335 %**) |
| Llama-3.1-8B | PPL ctx128/8 chunks | **4,97192** vs 5,0855 (**−2,23 %**) |
| Llama-3.1-8B | `compare-logits` (skip-bos) | top-1 **12/12**, max abs **0,527**, KL **0,00111** |
| Unit tests | `ihengine_tests` | **241/241** |

La PPL de Qwen2.5-7B coincide con el valor histórico del motor en la UHD 620
(`5,54337` frente a `5,54338`) y con `llama.cpp` (`5,5620`). El greedy de 7B se
separa de `llama.cpp` en el token 4 por un empate cercano (coma frente a punto)
y a partir de ahí la secuencia diverge; la PPL y el top-1 inicial confirman que
no es un fallo estructural: la ruta CPU cuantizada reproduce el resultado de la
ruta GPU ya validada. En 8B el greedy y el gate de logits pasan completos.

## Rendimiento (Qwen2.5-3B/7B, Llama-3.1-8B Q4_K_M)

Mediana de `ihengine bench --backend cpu --cpu-quantized`, pp32/tg8, 2
repeticiones, host sin otra carga:

| Modelo | Prefill tok/s | Decode tok/s | RSS |
|---|---:|---:|---:|
| Qwen2.5-3B | **12,98** | **8,09** | 2,07 GB |
| Qwen2.5-7B | **5,84** | **3,89** | 4,82 GB |
| Llama-3.1-8B | **5,72** | **3,61** | 5,09 GB |

Para comparar, la misma K2200 da 11,3/2,45 en 3B y no puede cargar 7B/8B
(`OpenCL error -4`). En 3B la CPU cuantizada supera a la GPU en ambos
(12,98/8,09 vs 11,34/2,45 tok/s). La CPU cuantizada es, por tanto, la única
ruta a 7B/8B en este host, con un decode de ~4 tok/s.

## Límites

- No es una ruta de promoción de rendimiento: es una ruta de capacidad. El
  objetivo es que 7B/8B funcionen con 15 GB de RAM.
- No hay MoE en CPU: el grafo MoE sigue siendo OpenCL y la K2200 no tiene
  subgrupos.
- Q5_K no está implementado en `CpuMatrix`; si un GGUF lo usa, la ruta cuantizada
  devuelve `unsupported` en vez de expandir silenciosamente a float32.
- El swapfile de 8 GB creado para los gates float32 de 3B no es necesario para
  7B/8B cuantizados; se puede retirar con
  `sudo swapoff /swapfile && sudo rm /swapfile`.

Evidencia: [`workspace/diagnoses/engine-cpu-quantized-20261202/`](../workspace/diagnoses/engine-cpu-quantized-20261202/).
