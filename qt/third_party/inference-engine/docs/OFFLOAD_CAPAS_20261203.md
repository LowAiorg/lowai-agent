# Offload de capas: revisión y plan (2026-12-03)

## Situación

La K2200 tiene 4 GB. Los modelos que no caben:

| Modelo | Pesos | CPU cuantizada 15 GB | GPU 4 GB |
|---|---:|---|---|
| Qwen2.5-7B Q4_K_M | 4,7 GB | 5,84/3,89 tok/s | no cabe |
| Llama-3.1-8B Q4_K_M | 4,9 GB | 5,72/3,61 tok/s | no cabe |
| Qwen2.5-7B Q3_K | 3,1 GB | 5,70/0,71 tok/s | 2,92/1,43 tok/s |

## Dos diseños posibles

### A. Split persistente por capas

Las primeras N capas viven en VRAM y el resto en RAM; el estado oculto se
transfiere una vez por capa frontera.

- Requiere un backend híbrido: `OpenCLModel` limitado a un rango de capas y
  `LlamaCpu` que arranque desde ese rango, cada uno con su KV.
- Coste de ingeniería: **L**.
- Ventaja: sin transferir pesos por token; el PCIe sólo mueve activaciones
  (kilobytes).
- Para 7B/8B el beneficio esperado es bajo: la CPU ya hace 3,6–5,8 tok/s y el
  split añade sincronización. Para un 13B Q4 (~7,3 GB) sí permitiría ejecutarlo,
  probablemente a 1,5–2,5 tok/s.

### B. Streaming de pesos por capa

El grafo sigue entero en la GPU; las capas que no caben se suben desde RAM
antes de ejecutarse y se reutiliza un buffer.

- PCIe 3.0 x16 ~12 GB/s: liberar 0,8 GB por token cuesta ~0,07 s, techo ~14
  tok/s antes de cómputo.
- Implementación: buffers de staging por rol, sincronización por capa y
  contabilidad de VRAM; **L**.
- Ventaja: no hay que partir el grafo. Inconveniente: más tráfico y complejidad
  de cola; en prefill se amortiza, en decode no.

## Recomendación

1. Para 7B/8B **no implementar offload**: la CPU cuantizada con Q4_K ya es más
   rápida y conserva calidad.
2. Si el objetivo es **13B+**, implementar el **split persistente por capas**
   (opción A); es el único que puede superar a la CPU sin convertir el PCIe en
   cuello de botella.
3. Alternativa más simple y probablemente mejor: una GPU de 12 GB. El motor ya
   ejecuta 7B/8B sin tocar el grafo.

## Gate para una futura implementación

- Elegir split por presupuesto real de VRAM (tensores + KV + scratch).
- Comparar contra CPU cuantizada y `llama.cpp` con el mismo modelo.
- PPL/top-1/greedy, RSS/VRAM y pp/tg; sin regresión en dense.
- Fallar explícitamente si el split deja una capa sin backend o el modelo no
  cabe en RAM.

No hay código de offload en el motor todavía; este documento fija el diseño y
los criterios antes de abrir esa línea.

## Nota sobre “arquitectura nueva”

Una arquitectura nueva no es un tipo de cuantización ni un offload: es una
familia de modelo con otro grafo y otro tokenizer. Ejemplos del workspace:

- **Gemma 4**: SWA, embeddings por capa, dos bases RoPE, tokenizer `gemma4`.
- **Qwen3.5**: híbrido SSM/atención, convolución 1D, scan selectivo, RoPE por
  secciones y tokenizer `qwen35`.

Integrarlas exige resolver arquitectura, validar tensores, cargar pesos, escribir
el forward y los kernels, y pasar gates de calidad. No se resuelve cambiando el
tipo de cuantización ni moviendo capas entre CPU y GPU.
