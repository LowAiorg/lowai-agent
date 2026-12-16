# Registro histórico de pruebas, catálogo y licencias

> La interfaz GTK/Python histórica fue retirada. Genesys Desktop Agent usa la aplicación Qt y la memoria Memvid se integra mediante el sidecar `genesys-da-memvid`.

Este archivo conserva las matrices de la migración y el índice de pruebas de
diciembre de 2026. Las cifras, cantidades de modelos y estados de cada campaña
corresponden a su fecha. El catálogo incorporó LFM2.5-230M después de la serie
original de 22 modelos y DeepSeek-Coder-V2-Lite como modelo 24 el 16
de diciembre. Las pruebas antiguas no certifican el motor actual.

La [especificación de latencia](SDD-MAESTRO.md) define las pruebas actuales.
El manifiesto de verificación del 8 de diciembre conserva los resultados
de Rust y Python de ese día. Al iniciar esta campaña, nueve de las 36
fuentes ya diferían de las huellas en ese manifiesto. Por eso el modo
`--strict-sources` rechaza la comparación histórica. Las medidas del
motor C++ tienen [huellas independientes](evidencias/latencia-2026-12-14/huellas.json).

## Requisitos históricos del MVP

Estos requisitos conservan los criterios anteriores de trazabilidad. El estado de cada fila corresponde a la prueba original.

### Requisitos y criterios de aceptación

| ID | Requisito verificable | Criterio / situación |
|---|---|---|
| RF-01 | Selección y migración | Mantener ruta del GGUF existente y datos al seleccionar; las configuraciones antiguas de catálogo con sus plantillas predeterminadas se interpretan como `auto` en ejecución. Test unitario realizado. |
| RF-02 | Plantilla de modelo | En `auto`, usar la plantilla de metadatos reconocida por el llama.cpp incluido, añadir BOS según vocabulario y fallar si falta o no se reconoce. Familias locales probadas; CodeLlama 7B funciona con `manual:llama2`; DeepSeek Coder 6.7B usa `manual:deepseek` pero aún muestra U+FFFD en `code`. |
| RF-03 | Salida | Generar sin marcadores de formato visibles en casos de prueba, con sistema, historial y final de turno adecuados. T3 CPU automatizado en dieciocho modelos con dos turnos, UTF-8, RAG, code/title/plan. Historial/herramientas por familia y EOG automático pendientes. |
| RF-04 | Memoria insuficiente | Mostrar causa, contexto y capas solicitadas; no marcar como resultado válido un error o aborto. Fallos reproducidos; presentación de aborto nativo en GTK pendiente. |
| RF-05 | CPU y CUDA | Declarar capacidad del backend y capas solicitadas; evitar convertir silenciosamente un resultado fallido de GPU en un resultado CPU. La cantidad realmente descargada aún no se instrumenta. |
| RF-06 | Caché y lotes | Aceptar tipos KV configurables y un lote inferior al predeterminado sin cambiar el contexto. Probado `f16/turbo3`, 8192 y lote 128 en Gemma 3. |
| RF-07 | Integridad | Descargar de forma atómica y verificar hash y tamaño de cada modelo catalogado. Hashes/revisiones incorporados y descarga común implementada. Comprueba longitud HTTP cuando existe y SHA-256 cuando se proporciona; `size_mb` solo orienta al usuario. La API de Hugging Face confirmó revisión, tamaño y SHA-256 LFS de 22/22; los 22 archivos locales coinciden. ENOSPC real en tmpfs, directorio de solo lectura y SIGKILL no publicaron archivo final. **Pendiente:** fsync fallido, corte de alimentación, filesystem remoto y otras máquinas. |
| RF-08 | Benchmark | Aislar datos, fijar parámetros, registrar identidad de binario/modelo, hardware, repeticiones, respuestas y fallos. Implementado en script; aislamiento de carga externa y medición de memoria pico pendientes. |
| RF-09 | Muestreo y métricas | A temperatura cero, usar greedy; contar tokens emitidos y definir cada tasa. Implementado; falta medir por separado prefill, primer token y decodificación. |
| RF-10 | Compatibilidad completa | Probar las 22 combinaciones exactas, por revisión/hash y backend en una máquina con recursos suficientes; conservar resultado y logs. **Pendiente.** |
| RF-11 | No pérdida de datos | Las pruebas de modelo/benchmark no modifican configuración ni conversaciones de producción. El script usa `GENESYS_HOME` temporal y rutas GGUF de solo lectura. |

El inventario de licencias por modelo está en
[el inventario](#inventario-histórico-de-licencias-de-los-pesos). Es el metadato declarado en Hugging
Face con enlace a la model card; no constituye aprobación legal y requiere
revisión humana antes de distribuir o anunciar compatibilidad.

Requisitos no funcionales: no registrar conversaciones privadas en la evidencia de pruebas; tolerar cancelación y errores de E/S; mantener el protocolo JSON compatible al añadir campos; distinguir fallos de entorno de fallos de modelo; documentar licencias y versiones. Los números de rendimiento no constituyen una garantía ni una clasificación universal.

## Matriz histórica de pruebas

### Trazabilidad de requisitos y cierre

| Requisito | Entregable actual | Criterio aún pendiente |
|---|---|---|
| RF-01 selección | Migración probada y preservación de rutas | Selección/reinicio real en GTK por familia |
| RF-02 plantilla | Metadatos GGUF y fallo temprano; smoke Gemma/Qwen/Llama | Referencia oficial y roles de cada revisión |
| RF-03 salida | Casos cortos con familias locales | Historial, UTF-8 entre tokens, herramientas y EOG por modelo |
| RF-04 fallos | Logs nativos y salida de aborto simulado | Aborto CUDA real observado y recuperado desde GTK |
| RF-05 CPU/CUDA | Capacidad y capas solicitadas en `ready` | Capas reales y memoria efectiva por dispositivo |
| RF-06 caché/lote | Gemma 3 con contexto 8192, lote 128 y V turbo3 | Llenado de contexto y otras combinaciones KV/modelo |
| RF-07 integridad | DL-01…DL-16, catálogo con hash/revisión, 22/22 metadatos HF, 22/22 archivos locales y ENOSPC/solo lectura/SIGKILL reales | fsync fallido, corte de alimentación, filesystem remoto, otras máquinas y revisión legal |
| RF-08 benchmark | Ejecutable aislado, JSON y hashes | Memoria pico y carga externa controlada |
| RF-09 métricas | Greedy y conteo real de tokens | Prefill, TTFT y decode medidos por separado |
| RF-10 catálogo completo | Matriz de modelos | Todos los modelos con T3/T4 y licencia documentada |
| RF-11 datos | Directorios temporales en pruebas y benchmark | Actualización e instalación limpia con datos de prueba |

### Matriz de modelos

Las pruebas de integración T3 y de compatibilidad T4 pertenecen al motor y
plataforma de cada campaña. Los identificadores y las huellas completas están
en el [catálogo](../memvid-agent-core/src/models_catalog.json).

| ID | SHA-256 (prefijo) | Evidencia histórica | T3/T4 completos | Licencia (metadato HF) |
|---|---|---|---|---|
| `smollm2-360m` | `2fa3f013dcdd` | T3 CPU automatizado; hash exacto; respuestas repetitivas en el smoke | T3 CPU sí; T4 pendiente | HF: Apache-2.0 |
| `qwen2.5-coder-0.5b` | `8c3d7a77d612` | T3 CPU automatizado; hash exacto | T3 CPU sí; T4 pendiente | HF: Apache-2.0 |
| `qwen2.5-coder-1.5b` | `f530705d4476` | T3 CPU automatizado; hash exacto | T3 CPU sí; T4 pendiente | HF: Apache-2.0 |
| `qwen2.5-0.5b` | `74a4da8c9fdb` | T3 CPU automatizado; hash exacto | T3 CPU sí; T4 pendiente | HF: Apache-2.0 |
| `qwen2.5-1.5b` | `1adf0b11065d` | T3 CPU automatizado; hash de catálogo coincide; T3 CUDA con 4 capas | T3 CPU sí; T4 parcial (CUDA 4 capas) | HF: Apache-2.0 |
| `qwen2.5-3b` | `9c9f56a391a3` | T3 CPU automatizado; hash exacto | T3 CPU sí; T4 pendiente | HF: other (revisar) |
| `smollm3-3b` | `4de907d2d388` | T3 con marcadores `<think>` visibles; hash exacto | No apto aún; requiere manejo de razonamiento | HF: Apache-2.0 |
| `phi4-mini` | `01999f17c39c` | T3 CPU automatizado; hash exacto | T3 CPU sí; T4 pendiente | HF: no declarada |
| `qwen3-4b` | `2fde00ce69dd` | T3 CPU automatizado; hash exacto | T3 CPU sí; T4 pendiente | HF: no declarada |
| `qwen3.5-4b` | `00fe7986ff5f` | T3 con marcadores `<think>` visibles; hash exacto | No apto aún; requiere manejo de razonamiento | HF: Apache-2.0 |
| `gemma3-4b` | `499603024258` | T3 CPU automatizado (2 turnos, UTF-8, RAG, code/title/plan); smoke exacto CPU; CUDA OOM a 2 capas | T3 CPU sí; T4 OOM controlado | HF: no declarada |
| `llama-3.2-1b` | `1d0e9419ec4e` | T3 CPU automatizado; hash exacto; repite el primer turno en el smoke | T3 CPU sí; T4 pendiente | HF: no declarada |
| `llama-3.2-3b` | `6c99cc00ae91` | T3 CPU automatizado; smoke exacto CPU; CUDA OOM a 2 capas | T3 CPU sí; T4 OOM controlado | HF: Llama 3.2 |
| `minicpm3-4b` | `64913247e927` | T3 CPU automatizado; hash exacto | T3 CPU sí; T4 pendiente | HF: no declarada |
| `deepseek-coder-v2-lite` | `603bd3f8a028` | 16 de diciembre, plantilla del GGUF | [CPU y OpenCL híbrido verificados](DEEPSEEK-V2.md) | HF: other (revisar) |
| `deepseek-coder-6.7b` | `92da6238854f` | `auto` falla por plantilla ausente; `manual:deepseek` genera pero introduce U+FFFD en el código | No apto aún; corrupción UTF-8 en `code` | HF: other (revisar) |
| `qwen2.5-coder-7b` | `1664fccab734` | T3 CPU automatizado; hash exacto | T3 CPU sí; T4 pendiente | HF: Apache-2.0 |
| `qwen3-8b` | `d98cdcbd03e1` | T3 con marcadores `<think>` visibles; hash exacto | No apto aún; requiere manejo de razonamiento | HF: Apache-2.0 |
| `lfm2.5-8b-a1b` | `4923ec14f06b` | T3 CPU automatizado; hash exacto; razonamiento interno oculto correctamente | T3 CPU sí; T4 pendiente | HF: other (revisar) |
| `lfm2.5-230m` | `7bbd90384d3d` | Perfil rápido CPU y OpenCL | Banco de conversación de cuatro turnos | HF: other (revisar) |
| `mistral-7b` | `14850c84ff9f` | T3 CPU automatizado; hash exacto | T3 CPU sí; T4 pendiente | HF: no declarada |
| `codellama-7b` | `0701500c591c` | T3 CPU automatizado con `manual:llama2`; hash exacto | T3 CPU sí; T4 pendiente | HF: Llama 2 |
| `phi4-14b` | `009aba717c09` | T3 CPU automatizado; hash exacto | T3 CPU sí; T4 pendiente | HF: MIT |
| `gemma2-9b` | `13b2a7b4115b` | T3 CPU automatizado; hash exacto | T3 CPU sí; T4 pendiente | HF: Gemma |

## Inventario histórico de licencias de los pesos

Metadatos registrados el 6 de diciembre de 2026. Para cada peso rige la licencia de su repositorio.

### Tabla

| ID | Modelo | Licencia HF | Model card | Revisión legal |
|---|---|---|---|---|
| `smollm2-360m` | SmolLM2-360M-Instruct | Apache-2.0 | [Abrir](https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF) | Pendiente de confirmar uso/redistribución |
| `qwen2.5-coder-0.5b` | Qwen2.5-Coder-0.5B-Instruct | Apache-2.0 | [Abrir](https://huggingface.co/unsloth/Qwen2.5-Coder-0.5B-Instruct-GGUF) | Pendiente de confirmar uso/redistribución |
| `qwen2.5-coder-1.5b` | Qwen2.5-Coder-1.5B-Instruct | Apache-2.0 | [Abrir](https://huggingface.co/bartowski/Qwen2.5-Coder-1.5B-Instruct-GGUF) | Pendiente de confirmar uso/redistribución |
| `qwen2.5-0.5b` | Qwen2.5-0.5B-Instruct | Apache-2.0 | [Abrir](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) | Pendiente de confirmar uso/redistribución |
| `qwen2.5-1.5b` | Qwen2.5-1.5B-Instruct | Apache-2.0 | [Abrir](https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF) | Pendiente de confirmar uso/redistribución |
| `qwen2.5-3b` | Qwen2.5-3B-Instruct | other (revisar) | [Abrir](https://huggingface.co/bartowski/Qwen2.5-3B-Instruct-GGUF) | Pendiente; revisar términos |
| `smollm3-3b` | SmolLM3-3B-Instruct | Apache-2.0 | [Abrir](https://huggingface.co/unsloth/SmolLM3-3B-GGUF) | Pendiente de confirmar uso/redistribución |
| `phi4-mini` | Phi-4-mini-Instruct | No declarada | [Abrir](https://huggingface.co/bartowski/microsoft_Phi-4-mini-instruct-GGUF) | Pendiente; revisar términos |
| `qwen3-4b` | Qwen3-4B-Instruct | No declarada | [Abrir](https://huggingface.co/bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF) | Pendiente; revisar términos |
| `qwen3.5-4b` | Qwen3.5-4B-Instruct | Apache-2.0 | [Abrir](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) | Pendiente de confirmar uso/redistribución |
| `gemma3-4b` | Gemma-3-4B-Instruct | No declarada | [Abrir](https://huggingface.co/bartowski/google_gemma-3-4b-it-GGUF) | Pendiente; revisar términos |
| `llama-3.2-1b` | Llama-3.2-1B-Instruct | No declarada | [Abrir](https://huggingface.co/hugging-quants/Llama-3.2-1B-Instruct-Q4_K_M-GGUF) | Pendiente; revisar términos |
| `llama-3.2-3b` | Llama-3.2-3B-Instruct | Llama 3.2 | [Abrir](https://huggingface.co/unsloth/Llama-3.2-3B-Instruct-GGUF) | Pendiente de confirmar uso/redistribución |
| `minicpm3-4b` | MiniCPM3-4B | No declarada | [Abrir](https://huggingface.co/openbmb/MiniCPM3-4B-GGUF) | Pendiente; revisar términos |
| `deepseek-coder-v2-lite` | DeepSeek-Coder-V2-Lite-Instruct | other (revisar) | [Abrir](https://huggingface.co/lmstudio-community/DeepSeek-Coder-V2-Lite-Instruct-GGUF) | Revisar deepseek-license antes de redistribuir |
| `deepseek-coder-6.7b` | DeepSeek-Coder-6.7B-Instruct | other (revisar) | [Abrir](https://huggingface.co/TheBloke/deepseek-coder-6.7B-instruct-GGUF) | Pendiente; revisar términos |
| `qwen2.5-coder-7b` | Qwen2.5-Coder-7B-Instruct | Apache-2.0 | [Abrir](https://huggingface.co/bartowski/Qwen2.5-Coder-7B-Instruct-GGUF) | Pendiente de confirmar uso/redistribución |
| `qwen3-8b` | Qwen3-8B-Instruct | Apache-2.0 | [Abrir](https://huggingface.co/Qwen/Qwen3-8B-GGUF) | Pendiente de confirmar uso/redistribución |
| `lfm2.5-8b-a1b` | LFM2.5-8B-A1B | other (revisar) | [Abrir](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF) | Pendiente; revisar LFM Open License 1.0 |
| `lfm2.5-230m` | LFM2.5-230M | other (revisar) | [Ficha del modelo](https://huggingface.co/LiquidAI/LFM2.5-230M-GGUF) | Pesos separados de Genesys Desktop Agent |
| `mistral-7b` | Mistral-7B-Instruct-v0.3 | No declarada | [Abrir](https://huggingface.co/MaziyarPanahi/Mistral-7B-Instruct-v0.3-GGUF) | Pendiente; revisar términos |
| `codellama-7b` | CodeLlama-7B-Instruct | Llama 2 | [Abrir](https://huggingface.co/TheBloke/CodeLlama-7B-Instruct-GGUF) | Pendiente de confirmar uso/redistribución |
| `phi4-14b` | Phi-4-14B | MIT | [Abrir](https://huggingface.co/bartowski/phi-4-GGUF) | Pendiente de confirmar uso/redistribución |
| `gemma2-9b` | Gemma-2-9B-It | Gemma | [Abrir](https://huggingface.co/bartowski/gemma-2-9b-it-GGUF) | Pendiente de confirmar uso/redistribución |

## Evidencia histórica

- [ajustes-inferencia-backend.log](evidencias/ajustes-inferencia-backend.log)
- [ajustes-inferencia-rust.log](evidencias/ajustes-inferencia-rust.log)
- [ajustes-inferencia-tests.log](evidencias/ajustes-inferencia-tests.log)
- [almacenamiento-fallos-2026-12-06.json](evidencias/almacenamiento-fallos-2026-12-06.json)
- [catalogo-head.json](evidencias/catalogo-head.json)
- [catalogo-hf-metadatos.json](evidencias/catalogo-hf-metadatos.json)
- [catalogo-hf-verificacion.json](evidencias/catalogo-hf-verificacion.json)
- [cpu-carga-10-2026-12-12.json](evidencias/cpu-carga-10-2026-12-12.json)
- [cpu-cold-5-2026-12-12.json](evidencias/cpu-cold-5-2026-12-12.json)
- [cpu-hilos-2-8-2026-12-12.json](evidencias/cpu-hilos-2-8-2026-12-12.json)
- [cpu-order-10-2026-12-12.json](evidencias/cpu-order-10-2026-12-12.json)
- [cpu-qwen05-20-2026-12-12.json](evidencias/cpu-qwen05-20-2026-12-12.json)
- [cpu-qwen15-20-2026-12-12.json](evidencias/cpu-qwen15-20-2026-12-12.json)
- [gpu-qwen-20-2026-12-13.json](evidencias/gpu-qwen-20-2026-12-13.json)
- [backend-auto-2026-12-13.json](evidencias/backend-auto-2026-12-13.json)
- [continuacion-gemma3-cpu-turbo3.json](evidencias/continuacion-gemma3-cpu-turbo3.json)
- [diff-check.log](evidencias/continuacion-sdd/diff-check.log)
- [genesys-fmt.log](evidencias/continuacion-sdd/genesys-fmt.log)
- [genesys-tests.log](evidencias/continuacion-sdd/genesys-tests.log)
- [motor-clippy.log](evidencias/continuacion-sdd/motor-clippy.log)
- [motor-fmt.log](evidencias/continuacion-sdd/motor-fmt.log)
- [motor-tests.log](evidencias/continuacion-sdd/motor-tests.log)
- [python-tests.log](evidencias/continuacion-sdd/python-tests.log)
- [continuacion-sdd-documentacion.json](evidencias/continuacion-sdd-documentacion.json)
- [continuacion-sdd-verificacion.json](evidencias/continuacion-sdd-verificacion.json)
- [cuda-oom-gemma3-2capas-2026-12-06.json](evidencias/cuda-oom-gemma3-2capas-2026-12-06.json)
- [cuda-oom-llama-3.2-3b-2capas-2026-12-06.json](evidencias/cuda-oom-llama-3.2-3b-2capas-2026-12-06.json)
- [gemma3-cpu-turbo3-8192.json](evidencias/gemma3-cpu-turbo3-8192.json)
- [gemma3-cuda-1024.json](evidencias/gemma3-cuda-1024.json)
- [gemma3-cuda-8192.json](evidencias/gemma3-cuda-8192.json)
- [gemma3-cuda-turbo3-8192-10capas.json](evidencias/gemma3-cuda-turbo3-8192-10capas.json)
- [gemma3-cuda-turbo3-8192-lote128.json](evidencias/gemma3-cuda-turbo3-8192-lote128.json)
- [gemma3-cuda-turbo3-8192.json](evidencias/gemma3-cuda-turbo3-8192.json)
- [gemma3-cuda-turbo3-entrada-larga.json](evidencias/gemma3-cuda-turbo3-entrada-larga.json)
- [gemma3-cuda-turbo3-final-1800-10capas.json](evidencias/gemma3-cuda-turbo3-final-1800-10capas.json)
- [gemma3-cuda-turbo3-final-1800.json](evidencias/gemma3-cuda-turbo3-final-1800.json)
- [gpu-inferencia-larga.json](evidencias/gpu-inferencia-larga.json)
- [gpu-optimizacion-2026-12-12.json](evidencias/gpu-optimizacion-2026-12-12.json)
- [gpu-attention-f16-sg-2026-12-12.json](evidencias/gpu-attention-f16-sg-2026-12-12.json)
- [gpu-attention-quant-sg-2026-12-12.json](evidencias/gpu-attention-quant-sg-2026-12-12.json)
- [gpu-attention-sg-2026-12-12.json](evidencias/gpu-attention-sg-2026-12-12.json)
- [dflash-2026-12-12.json](evidencias/dflash-2026-12-12.json)
- [dspark-forward-2026-12-13.json](evidencias/dspark-forward-2026-12-13.json)
- [dspark-opencl-2026-12-13.json](evidencias/dspark-opencl-2026-12-13.json)
- [mv2-rank-2026-12-13.json](evidencias/mv2-rank-2026-12-13.json)
- [mv2-embedding-cache-2026-12-13.json](evidencias/mv2-embedding-cache-2026-12-13.json)
- [mv2-dedicated-embedding-2026-12-13.json](evidencias/mv2-dedicated-embedding-2026-12-13.json)
- [gpu-speculative-2026-12-12.json](evidencias/gpu-speculative-2026-12-12.json)
- [gpu-moe-2026-12-12.json](evidencias/gpu-moe-2026-12-12.json)
- [gpu-moe-agrupado-2026-12-12.json](evidencias/gpu-moe-agrupado-2026-12-12.json)
- [gpu-moe-olmoe-2026-12-12.json](evidencias/gpu-moe-olmoe-2026-12-12.json)
- [gpu-tunado-2026-12-12.json](evidencias/gpu-tunado-2026-12-12.json)
- [incompatible-codellama-7b-2026-12-06.json](evidencias/incompatible-codellama-7b-2026-12-06.json)
- [incompatible-deepseek-coder-6.7b-2026-12-06.json](evidencias/incompatible-deepseek-coder-6.7b-2026-12-06.json)
- [integracion-sdd-checks.json](evidencias/integracion-sdd-checks.json)
- [marcadores-qwen3-8b-2026-12-06.json](evidencias/marcadores-qwen3-8b-2026-12-06.json)
- [marcadores-qwen3.5-4b-2026-12-06.json](evidencias/marcadores-qwen3.5-4b-2026-12-06.json)
- [marcadores-smollm3-3b-2026-12-06.json](evidencias/marcadores-smollm3-3b-2026-12-06.json)
- [modelos-locales-verificacion.json](evidencias/modelos-locales-verificacion.json)
- [paquete-cpu-generico.json](evidencias/paquete-cpu-generico.json)
- [paquete-lifecycle-2026-12-12.json](evidencias/paquete-lifecycle-2026-12-12.json)
- [paquete-cuda-turbo3.json](evidencias/paquete-cuda-turbo3.json)
- [paquete-sdd-2026-12-06.json](evidencias/paquete-sdd-2026-12-06.json)
- [cambio-conversacion-lfm2-2026-12-12.json](evidencias/cambio-conversacion-lfm2-2026-12-12.json)
- [lfm2-20-2026-12-13.json](evidencias/lfm2-20-2026-12-13.json)
- [memory-prime-2026-12-13.json](evidencias/memory-prime-2026-12-13.json)
- [cache-points-2026-12-13.json](evidencias/cache-points-2026-12-13.json)
- [cancelacion-lfm2-2026-12-12.json](evidencias/cancelacion-lfm2-2026-12-12.json)
- [contexto-lleno-lfm2-2026-12-12.json](evidencias/contexto-lleno-lfm2-2026-12-12.json)
- [memoria-compartida-2026-12-12.json](evidencias/memoria-compartida-2026-12-12.json)
- [memoria-indice-2026-12-12.json](evidencias/memoria-indice-2026-12-12.json)
- [rewind-matriz-2026-12-12.json](evidencias/rewind-matriz-2026-12-12.json)
- [mv2-busqueda-2026-12-12.json](evidencias/mv2-busqueda-2026-12-12.json)
- [rewind-lfm2-2026-12-12.json](evidencias/rewind-lfm2-2026-12-12.json)
- [t3-codellama-7b-cpu-2026-12-06.json](evidencias/t3-codellama-7b-cpu-2026-12-06.json)
- [t3-gemma2-9b-cpu-2026-12-06.json](evidencias/t3-gemma2-9b-cpu-2026-12-06.json)
- [t3-gemma3-cpu-2026-12-06.json](evidencias/t3-gemma3-cpu-2026-12-06.json)
- [t3-lfm2.5-8b-a1b-cpu-2026-12-08.json](evidencias/t3-lfm2.5-8b-a1b-cpu-2026-12-08.json)
- [t3-llama-3.2-1b-cpu-2026-12-06.json](evidencias/t3-llama-3.2-1b-cpu-2026-12-06.json)
- [t3-llama-3.2-3b-cpu-2026-12-06.json](evidencias/t3-llama-3.2-3b-cpu-2026-12-06.json)
- [t3-minicpm3-4b-cpu-2026-12-06.json](evidencias/t3-minicpm3-4b-cpu-2026-12-06.json)
- [t3-mistral-7b-cpu-2026-12-06.json](evidencias/t3-mistral-7b-cpu-2026-12-06.json)
- [t3-phi4-14b-cpu-2026-12-06.json](evidencias/t3-phi4-14b-cpu-2026-12-06.json)
- [t3-phi4-mini-cpu-2026-12-06.json](evidencias/t3-phi4-mini-cpu-2026-12-06.json)
- [t3-qwen2.5-0.5b-cpu-2026-12-06.json](evidencias/t3-qwen2.5-0.5b-cpu-2026-12-06.json)
- [t3-qwen2.5-1.5b-cpu-2026-12-06.json](evidencias/t3-qwen2.5-1.5b-cpu-2026-12-06.json)
- [t3-qwen2.5-1.5b-cuda-4capas-2026-12-06.json](evidencias/t3-qwen2.5-1.5b-cuda-4capas-2026-12-06.json)
- [t3-qwen2.5-3b-cpu-2026-12-06.json](evidencias/t3-qwen2.5-3b-cpu-2026-12-06.json)
- [t3-qwen2.5-coder-0.5b-cpu-2026-12-06.json](evidencias/t3-qwen2.5-coder-0.5b-cpu-2026-12-06.json)
- [t3-qwen2.5-coder-1.5b-cpu-2026-12-06.json](evidencias/t3-qwen2.5-coder-1.5b-cpu-2026-12-06.json)
- [t3-qwen2.5-coder-7b-cpu-2026-12-06.json](evidencias/t3-qwen2.5-coder-7b-cpu-2026-12-06.json)
- [t3-qwen3-4b-cpu-2026-12-06.json](evidencias/t3-qwen3-4b-cpu-2026-12-06.json)
- [t3-smollm2-360m-cpu-2026-12-06.json](evidencias/t3-smollm2-360m-cpu-2026-12-06.json)
- [tres-modelos-cpu-1024.json](evidencias/tres-modelos-cpu-1024.json)
- [utf8-deepseek-coder-6.7b-2026-12-06.json](evidencias/utf8-deepseek-coder-6.7b-2026-12-06.json)
- [latencia-2026-12-09-resumen.json](evidencias/latencia-2026-12-09-resumen.json)
- [latencia-2026-12-09.jsonl](evidencias/latencia-2026-12-09.jsonl)
- [latencia-lfm2-20-sesiones-cpu.jsonl](evidencias/latencia-lfm2-20-sesiones-cpu.jsonl)
- [latencia-opencl-2026-12-09-resumen.json](evidencias/latencia-opencl-2026-12-09-resumen.json)
- [latencia-opencl-2026-12-09.jsonl](evidencias/latencia-opencl-2026-12-09.jsonl)
