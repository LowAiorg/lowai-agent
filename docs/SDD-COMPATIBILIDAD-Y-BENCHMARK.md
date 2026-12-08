# SDD: compatibilidad de modelos y benchmark de JULIA

Documentación relacionada: [README](../README.md) · [Guía de usuario](GUIA-USUARIO.md) · [Arquitectura](ARQUITECTURA.md) · [Desarrollo](DESARROLLO.md) · [Contexto para modelos](CONTEXTO-MODELO.md)

**Fecha:** 6 de diciembre de 2026  
**Producto:** JULIA de escritorio y su biblioteca interna `memvid-agent-core`  
**Estado:** segunda iteración: descargas unificadas y pruebas de fallos/concurrencia; la certificación de los 22 modelos sigue pendiente\
**Base:** commit `d0d35cb721d49a92aa57b9fccfcc59c8e0396a6d` con cambios locales; los hashes de los binarios y GGUF concretos figuran en las evidencias.

## 1. Objetivo y alcance

Permitir seleccionar y evaluar modelos GGUF de forma repetible, con respuestas formateadas según el modelo y fallos de carga diagnosticables. El alcance comprende la interfaz GTK, su protocolo JSON, el motor Rust, llama.cpp y TurboQuant, el catálogo, la configuración, CPU/CUDA, pruebas y documentación. Las fuentes y pruebas existentes se han revisado; no se ha realizado una auditoría de seguridad ni una certificación exhaustiva de todas las plataformas y modelos.

La meta de producto es que **cada entrada del catálogo** funcione cuando su GGUF, arquitectura, plantilla y recursos sean compatibles; cuando no lo sean, debe indicarse la causa sin presentar el resultado como válido. Ningún programa puede garantizar cualquier GGUF futuro o hacerlo caber en una GPU insuficiente. La disponibilidad de una URL tampoco demuestra la compatibilidad de inferencia.

## 2. Arquitectura y recorrido

```mermaid
flowchart LR
  U[Usuario] --> G[GTK: selección, chat, estado]
  G -->|JSON stdin/stdout| B[Backend Rust JULIA]
  B --> C[Configuración y catálogo]
  B --> A[Agent: historial y RAG por palabras]
  A --> P[Plantilla del GGUF o explícita]
  P --> L[llama.cpp: tokenizer, contexto, KV, sampler]
  L --> D[CPU o CUDA]
  A --> M[Memvid y conocimiento local]
  B --> G
  T[Benchmark aislado] -->|mismo protocolo| B
```

- [julia.py](../julia.py) selecciona el backend, guarda configuración y muestra eventos. En CPU fuerza cero capas GPU; en CUDA solicita 999 por defecto o respeta `JULIA_N_GPU_LAYERS`. Si detecta NVIDIA pero faltan `libcudart12`/`libcublas12`, ofrece instalarlas con `pkexec` y no activa GPU hasta que estén presentes.
- [src/main.rs](../src/main.rs) carga configuración, comprueba el archivo, inicializa el agente y atiende `chat`, `code`, `title`, `plan`, ingesta y cierre. Emite `ready`, `error` y métricas JSON.
- [context.rs](../memvid-agent-core/src/llama/context.rs) enlaza llama.cpp, crea contexto/KV, tokeniza y genera; [prompt.rs](../memvid-agent-core/src/prompt.rs) prepara mensajes; [generation.rs](../memvid-agent-core/src/generation.rs) aplica presupuesto de contexto y RAG.
- [models_catalog.json](../memvid-agent-core/src/models_catalog.json) contiene 22 referencias. Los pesos se descargan por separado y las conversaciones y el conocimiento permanecen en la carpeta de datos del usuario.
- [benchmark_models.py](../benchmark_models.py) lanza procesos en directorios temporales mediante `plan`: mide un completado sin historial, RAG ni herramientas. No pretende medir toda la aplicación ni la calidad del modelo.

## 3. Diagnóstico basado en evidencia

| ID | Hallazgo | Evidencia e impacto | Estado |
|---|---|---|---|
| H-01 | Las dos entradas Gemma usaban `chatml`. También había asignaciones genéricas para otras familias. | Antes del cambio, Gemma 3 cargó en CPU y devolvió repetidamente `<|im_start|>` en lugar de una respuesta. Su GGUF contiene una plantilla con `<start_of_turn>`. | Corregido para las entradas del catálogo mediante `auto`; compatibilidad individual pendiente. |
| H-02 | Gemma 3 en CUDA y contexto 8192 fallaba al crear la caché. | Con K/V `f16`, 999 capas solicitadas y 4 GiB de VRAM, falló una reserva de 928 MiB para KV: [evidencia](evidencias/gemma3-cuda-8192.json). | Diagnóstico detallado incorporado. Pruebas nuevas: Qwen 2.5 1.5B completó T3 con 4 capas CUDA; Gemma 3 y Llama 3.2 3B agotaron VRAM con 2 capas. Ajustar contexto, capas, lote o hardware sigue siendo necesario. |
| H-03 | TurboQuant no implica un límite de 1024 tokens. | Con K=`f16`, V=`turbo3`, contexto 8192 y lote 128, Gemma 3 produjo una respuesta en [CPU](evidencias/gemma3-cpu-turbo3-8192.json) y [CUDA](evidencias/gemma3-cuda-turbo3-8192-lote128.json); una [petición CUDA con 10 capas](evidencias/gemma3-cuda-turbo3-final-1800-10capas.json) tenía 1800 tokens de entrada. | Verificado para esa combinación concreta; no extrapolar a todos los modelos ni GPU. |
| H-04 | El contexto 8192 con TurboQuant y lote predeterminado tampoco cabía íntegramente en la GPU. | Con V=`turbo3` y 999 capas, falló una reserva de 2068 MiB del búfer de cálculo: [evidencia](evidencias/gemma3-cuda-turbo3-8192.json). Con 10 capas hubo un aborto en inferencia: [evidencia](evidencias/gemma3-cuda-turbo3-8192-10capas.json). | Se puede reducir el lote mediante `ATEN_N_BATCH`; no se ha demostrado que corrija todas las combinaciones. |
| H-05 | El callback de llama.cpp descartaba detalles de error. | El fallo se mostraba solo como `Failed to create context`. | Se capturan errores y se adjuntan al fallo; también se escriben en stderr para abortos nativos. GTK conserva el final de stderr y lo muestra si el proceso termina con error; probado con un aborto simulado. |
| H-06 | La temperatura cero seguía muestreando; el sampler se reiniciaba en cada token y el conteo retokenizaba la respuesta. | El código anterior creaba `dist(0)` en cada iteración y no seleccionaba `greedy` para `temp=0`. El texto retokenizado no necesariamente reproduce los tokens generados. | `temp=0` usa greedy, el sampler conserva su estado durante la respuesta y se cuentan los tokens emitidos. |
| H-07 | Originalmente, las 21 entradas tenían `sha256: null` y apuntaban a `main`. | El verificador solo puede comprobar el magic `GGUF` si falta hash. Se consultaron revisión, tamaño y SHA-256 en la [API de Hugging Face](evidencias/catalogo-hf-metadatos.json), se repitieron 21/21 con [verificación automatizada](evidencias/catalogo-hf-verificacion.json) y se verificaron los 21 archivos locales de entonces (hoy la evidencia cubre 22). | Las 21 URLs originales fijan revisión y hash publicado; revisión, tamaño, SHA-256 LFS y archivos locales coinciden. ENOSPC real, solo lectura y SIGKILL probados; faltan fsync fallido, corte de alimentación, filesystem remoto y otras máquinas; las licencias están inventariadas para revisión legal. Una configuración antigua conserva su hash anterior. |
| H-08 | Había dos rutas de descarga con garantías diferentes y un temporal compartido por destino. | La ruta del catálogo escribía directamente en el destino; la otra eliminaba `model.part` al comenzar, interfiriendo con otros intentos. | Corregido: ruta común, temporal exclusivo, publicación sin sobrescritura, checksum/firma y pruebas de cancelación, concurrencia y ENOSPC inyectado. Véase §5.5. |
| H-09 | La documentación y CI de producto no coincidían con el árbol real. | El README mencionaba un `build.yml` inexistente. | README corregido; CI de GitHub/Gitea ampliada con Python y backend JULIA. Pendiente ejecución remota y automatización de empaquetado/GPU. |
| H-10 | La mayoría de las pruebas no cargan un modelo real. | Las suites de Rust emplean `LlamaContext::null()` y las de escritorio omiten elementos ausentes. | Añadidas pruebas reales manuales y ejecutor reproducible; T3 CPU automatizado en dieciocho modelos; falta matriz completa con GGUF y GPU. |
| H-11 | La decodificación token a token insertaba U+FFFD cuando un carácter UTF-8 se repartía entre tokens. | El primer smoke T3 de Llama 3.2 3B y Qwen 2.5 1.5B produjo `��andú` en lugar de `ñandú`. | Corregido: `detokenize_bytes` acumula bytes y decodifica una vez al final. Los T3 de Gemma 3, Llama 3.2 3B y Qwen 2.5 1.5B devuelven `pingüino, ñandú, 日本語`. Quedan emojis y otros cortes por probar. |
| H-12 | Qwen3.5 4B, SmolLM3 3B y Qwen3 8B muestran marcadores de razonamiento `<think>` en la respuesta. | El smoke T3 falló con `Marcadores visibles en chat: <think` en los tres modelos. | Se añadió eliminación de bloques `<think>...</think>` cerrados en la respuesta final. Qwen3.5 y SmolLM3 siguen fallando por bloques sin cerrar o el límite de `title`; Qwen3 8B queda pendiente de reevaluar. No se consideran aptos para RF-03 todavía. |
| H-13 | DeepSeek Coder 6.7B y CodeLlama 7B no incluyen plantilla de chat en el GGUF. | El backend falla con `El GGUF no contiene una plantilla de chat. Configura una plantilla explícita compatible.` | Añadidas `manual:deepseek` y `manual:llama2`; CodeLlama 7B pasa T3 con `manual:llama2`. DeepSeek 6.7B recibe ahora BOS del tokenizador pero aún introduce U+FFFD en `code`; sigue bloqueado. |
| H-14 | LFM2.5 8B A1B es un modelo de razonamiento: gasta cientos de tokens en `<think>` antes de la respuesta final. | El primer T3 pasó chat, UTF-8, RAG y `code`, pero `title` quedó vacío con el límite fijo de 24 tokens. Las pruebas midieron 361 tokens para el título, 313 para un plan de agente y 738 para `code` simple. | Se ampliaron los presupuestos: título 512 en el motor, `code` 1024 y `plan` 1024 con espera de 300 s en la interfaz. El T3 completo pasa y el motor oculta el razonamiento. |

El texto de error exacto aportado por el usuario no estaba disponible durante esta investigación. Las pruebas reproducen fallos concretos de este equipo, no prueban que toda incidencia anterior tuviera la misma causa.

## 4. Requisitos y criterios de aceptación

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
| RF-11 | No pérdida de datos | Las pruebas de modelo/benchmark no modifican configuración ni conversaciones de producción. El script usa `JULIA_HOME` temporal y rutas GGUF de solo lectura. |

El inventario de licencias por modelo está en
[LICENCIAS-MODELOS.md](LICENCIAS-MODELOS.md). Es el metadato declarado en Hugging
Face con enlace a la model card; no constituye aprobación legal y requiere
revisión humana antes de distribuir o anunciar compatibilidad.

Requisitos no funcionales: no registrar conversaciones privadas en la evidencia de pruebas; tolerar cancelación y errores de E/S; mantener el protocolo JSON compatible al añadir campos; distinguir fallos de entorno de fallos de modelo; documentar licencias y versiones. Los números de rendimiento no constituyen una garantía ni una clasificación universal.

## 5. Diseño implementado

### 5.1 Plantillas, BOS y migración

Las entradas del catálogo usan `chat_template: "auto"` salvo dos excepciones verificadas por T3: `deepseek-coder-6.7b` usa `manual:deepseek` y `codellama-7b` usa `manual:llama2`, porque sus GGUF no incluyen plantilla. El motor obtiene `tokenizer.chat_template` del modelo y llama a `llama_chat_apply_template` en modo auto. Este reconocedor aplica una lista finita de plantillas mediante heurísticas: **no es un intérprete Jinja general**. Por tanto, tener metadatos no garantiza soporte. Antes de emitir `ready` se intenta aplicar la plantilla a un mensaje de prueba; si no es compatible, se devuelve un error. En modo auto la tokenización permite al vocabulario decidir si debe insertar BOS.

En JULIA, al cargar una configuración antigua de un modelo reconocido, la asignación de plantilla predeterminada anterior se cambia a `auto` en memoria sin reescribir el archivo. Una selección posterior actualiza la plantilla conservando la ruta existente. Un ajuste explícito `manual:chatml`, `manual:llama3`, `manual:mistral` o `manual:raw` evita esta migración; debe usarse solo si corresponde al GGUF. Para modelos personalizados se conserva la configuración existente. La ruta de `code`, `title` y `plan` usa el mismo formato que `chat`.

Las plantillas históricas explícitas y su formato se mantienen. El formato automático no sustituye las pruebas contra la plantilla oficial de cada revisión, especialmente con herramientas, roles consecutivos o modelos con pensamiento/multimodalidad. Solo se evalúa texto.

### 5.2 Memoria y TurboQuant

El tamaño del archivo no incluye la caché KV ni los búferes de cálculo. `model.n_ctx` define el contexto; `model.kv_type_k` y `model.kv_type_v` definen la caché; `ATEN_N_BATCH` permite reducir el lote de prompt, con máximo 2048 y nunca superior al contexto. Los tipos cuantizados habilitan flash attention. Por defecto K y V son `f16`: TurboQuant **no está activado automáticamente**.

Ejemplo comprobado para esta máquina, después de recompilar JULIA: `n_ctx=8192`, K=`f16`, V=`turbo3`, `ATEN_N_BATCH=128`, 10 capas solicitadas. Con 999 capas el resultado fue sensible a la VRAM libre: una prueba funcionó y otra abortó por falta de memoria. Una prueba puntual no garantiza que el mismo ajuste quepa cuando cambien el modelo, la VRAM libre, el backend o el tamaño efectivo de entrada. La salida `ready` registra lote y capas solicitadas; no mide capas efectivamente situadas en GPU.

### 5.3 Fallos y ciclo de vida

La inicialización conserva las líneas de error de llama.cpp y las añade a fallos recuperables de carga/contexto. Los errores nativos también van a stderr. Una referencia RAII al backend cubre inicializaciones fallidas y evita que los contextos nulos de pruebas decrementen indebidamente el contador. No se hace fallback automático de una inferencia fallida CUDA a CPU: el usuario puede seleccionar CPU y repetir la prueba con su etiqueta correspondiente.

Quedan pendientes la clasificación estable de errores, predicción de memoria y una prueba de aborto real en GTK. Los ajustes de contexto, lote y capas se incorporan en §14. El buffer de errores es global al proceso y debe revisarse antes de permitir varias inicializaciones concurrentes.

### 5.4 Muestreo y contabilidad

La cadena de muestreo se mantiene durante una respuesta; a temperatura positiva aplica top-k, top-p, temperatura y distribución con semilla fija 0. A temperatura cero usa greedy. El contador de salida cuenta tokens muestreados, excluyendo el token de fin. `prompt_tokens` incluye los tokens especiales añadidos al principio cuando `auto` los requiere.

`tokens_per_second = completion_tokens / elapsed_seconds`, donde `elapsed_ms` incluye procesar el prompt y generar la respuesta. No es velocidad pura de decodificación ni tiempo hasta primer token. La retokenización anterior no debe mezclarse con los resultados nuevos.

El motor elimina bloques `<think>...</think>` cerrados de la respuesta final para no mostrar marcadores de razonamiento. Un bloque sin cerrar se descarta hasta el final; si consume todo el presupuesto, la respuesta puede quedar vacía. `manual:deepseek` recibe BOS del tokenizador; `manual:llama2` incluye `<s>` explícito. Estas medidas no resuelven por sí solas los modelos con razonamiento largo.


### 5.5 Descarga común, integridad y concurrencia

`ModelsCatalog::download` construye la configuración de su entrada y delega en
`models::ensure_model`, que comparte implementación con el arranque de JULIA.
No se han añadido dependencias. El flujo es:

```mermaid
flowchart TD
  A[Modelo solicitado] --> B{¿Existe el destino?}
  B -->|Sí| C[Validar hash disponible y firma GGUF]
  C --> D[Devolver modelo o error sin eliminarlo]
  B -->|No| E[HTTP con timeout y temporal exclusivo]
  E --> F[Transferir y comprobar longitud HTTP]
  F --> G[Sincronizar archivo y validar hash/firma]
  G --> H{¿Cancelación?}
  H -->|Sí| I[Eliminar el temporal propio y devolver error]
  H -->|No| J[Publicar con enlace duro sin sobrescribir]
  J --> K{¿Otro proceso creó el destino?}
  K -->|Sí| C
  K -->|No| L[Eliminar temporal y sincronizar directorio]
```

Cada intento crea `.aten-model-<UUID>.part` con `create_new` en el mismo directorio
del destino. Un guard RAII elimina únicamente ese temporal ante retorno normal,
error recuperable o cancelación. Se valida la firma GGUF incluso si el hash
coincide. Los archivos existentes inválidos se conservan y causan error: la ruta
anterior del catálogo los borraba y volvía a descargar implícitamente.

La publicación usa `hard_link` porque `rename` en Unix puede sobrescribir un
destino creado por otra descarga. Si el destino apareció entre tanto, se valida
contra el hash esperado y la firma; si no coincide se informa del conflicto y
se conserva. Dos descargas pueden consumir ancho de banda simultáneamente, pero
no comparten temporal ni sobrescriben el destino. Sin hash, solo se puede validar
la firma, no demostrar que el archivo concurrente es el mismo modelo.

El archivo se sincroniza antes de publicarse; en Unix se sincroniza el directorio
después de retirar el temporal. Si falla esta última operación, se informa de que
el archivo ya se publicó pero no se garantizó durabilidad. Los sistemas de archivos
sin enlaces duros no admiten esta publicación y reciben un error explícito.

La cancelación se comprueba antes de conectar, entre lecturas y antes de publicar.
Una lectura bloqueada espera como máximo el timeout configurado de 60 segundos;
el timeout de conexión es de 20 segundos. `SIGKILL`, aborto nativo o pérdida de
alimentación no ejecutan destructores y pueden dejar temporales huérfanos. Nunca
se cargan como destino final y no se borran temporales de otros intentos. La
comprobación de longitud depende de HTTP; sin checksum, una descarga truncada con
firma GGUF podría pasar. Validar íntegramente el formato corresponde al cargador.

**Decisión D-01:** conservar el archivo existente ante discrepancias de integridad,
para no destruir otra conversión o el resultado de otro proceso. El usuario revisa
o mueve ese archivo antes de volver a descargar. **Decisión D-02:** publicación
atómica sin reemplazo, frente a una exclusión por bloqueo que requeriría resolver
bloqueos obsoletos. No se implementa reanudación ni deduplicación del tráfico.

## 6. Plan y matriz de pruebas

| Nivel | Casos mínimos | Ejecución / estado |
|---|---|---|
| T0: estático | Formato, compilación bloqueada, lint, esquema del catálogo y configuración anterior. | Rust y Python locales; repetir en CI. |
| T1: unitario | Plantilla Gemma con sistema e historial; plantilla desconocida; BOS; `manual:`; migración; fallo de memoria; tamaños de lote; sampler greedy; recuento; errores y muestra incompleta. | Pruebas añadidas; algunos casos de tokenización y métricas requieren GGUF real. |
| T2: integración | Cambio de modelo existente, reinicio, descarga parcial/cancelada/checksum, permisos, bloqueo y persistencia; JSON `ready`/`error`. | Descarga común, checksum, longitud, cancelación, concurrencia y publicación probados con HTTP local; recuperación real de abortos pendiente. |
| T3: real por modelo | SHA y revisión exactos; cargar, una respuesta, dos turnos, prompt con RAG, code/title/plan y caracteres UTF-8; verificar marcadores y EOG. | T3 CPU automatizado en dieciocho modelos con hashes de catálogo; SmolLM3 3B y Qwen3.5 4B bloqueados por `<think>` visible; T4 parcial en Qwen 2.5 1.5B; matriz completa y T4 pendientes. |
| T4: recursos | CPU genérica/AVX2, CUDA con memoria suficiente/insuficiente, sin driver, contextos cortos y largos, KV y batch configurables. | K2200 probado: Qwen 2.5 1.5B con 4 capas CUDA completó T3; Gemma 3 y Llama 3.2 3B fallaron con OOM a 2 capas. Otras GPU y arquitecturas pendientes. |
| T5: producto | Selección GTK, descarga real, reinicio, voz y sandbox, instalación limpia `.deb`, actualización y conservación de datos. | No repetido de extremo a extremo en esta intervención. |
| T6: rendimiento/calidad | Warm-up, varias repeticiones, muestras fijadas, mediana/dispersión, RAM/VRAM pico, prefill, decode y evaluación de respuestas. | Script inicial implementado; protocolo y métricas adicionales pendientes. |

Matriz de catálogo: dieciocho modelos tienen **T3 CPU automatizado** y un archivo local cuyo SHA-256 coincide con la revisión publicada: `gemma3-4b`, `llama-3.2-3b`, `qwen2.5-1.5b`, `smollm2-360m`, `qwen2.5-coder-0.5b`, `qwen2.5-0.5b`, `llama-3.2-1b`, `qwen2.5-coder-1.5b`, `qwen2.5-3b`, `phi4-mini`, `qwen3-4b`, `minicpm3-4b`, `mistral-7b`, `qwen2.5-coder-7b`, `gemma2-9b`, `phi4-14b`, `lfm2.5-8b-a1b` y `codellama-7b` (con `manual:llama2`). Qwen 2.5 1.5B tiene además T4 parcial con 4 capas CUDA; Gemma 3 y Llama 3.2 3B agotaron VRAM a 2 capas. SmolLM3 3B, Qwen3.5 4B y Qwen3 8B muestran marcadores `<think>` visibles: no se consideran aptos para RF-03 hasta manejar razonamiento. LFM2.5 8B A1B también razona, pero el motor oculta el bloque y los presupuestos de título, código y plan se ampliaron para que quepa la respuesta final. DeepSeek Coder 6.7B no incluye plantilla; con `manual:deepseek` genera pero introduce U+FFFD en el código, así que sigue bloqueado. SmolLM2 y Llama 3.2 1B dieron respuestas repetitivas. Los 22 modelos tienen alguna prueba T3: 18 válidos y 4 bloqueados. Para considerar una fila certificada se necesitan identificador, URL con revisión fija, SHA-256, licencia, backend, pruebas T3/T4 y resultado reproducible; T4 completo sigue pendiente.

## 7. Evidencias y resultados observados

Equipo: Intel Xeon E5-2650 v4, ~15,5 GiB RAM, Linux x86-64 y Quadro K2200 de 4096 MiB, driver 580.196.07. La VRAM libre fue de aproximadamente 3,3 GiB; no se aisló toda la carga del equipo.

| Prueba | Resultado | Evidencia |
|---|---|---|
| Tres modelos locales, CPU, K/V `f16`, contexto 1024, 4 hilos, 1 calentamiento y 3 muestras de hasta 24 tokens | Gemma 3: mediana 5,86; Qwen 2.5 1,5B: 13,20; Llama 3.2 3B: 6,48 tokens/s según la definición de §5.4. Respuestas repetidas con greedy. | [JSON CPU](evidencias/tres-modelos-cpu-1024.json) |
| Gemma 3, CUDA, K/V `f16`, contexto 1024, 10 capas solicitadas, 1 calentamiento y 3 muestras | Mediana 5,58 tokens/s; respuestas coherentes pero cortadas al límite de 24 tokens. | [JSON CUDA](evidencias/gemma3-cuda-1024.json) |
| Gemma 3, CUDA, K=`f16`, V=`turbo3`, contexto 8192, lote 128, 999 capas solicitadas | Una respuesta de 12 tokens con prompt corto; estado correcto. | [JSON TurboQuant CUDA](evidencias/gemma3-cuda-turbo3-8192-lote128.json) |
| Gemma 3, CPU, mismos KV/contexto/lote | Una respuesta de 12 tokens con prompt corto; estado correcto. | [JSON TurboQuant CPU](evidencias/gemma3-cpu-turbo3-8192.json) |
| Gemma 3, CUDA, K=`f16`, V=`turbo3`, contexto 8192 y lote 128, entrada larga | 1800 tokens de prompt, respuesta `Blanca.` de 4 tokens; tiempo de prompt y generación 22,602 s. No demuestra el llenado completo de 8192 tokens. | [JSON entrada larga](evidencias/gemma3-cuda-turbo3-entrada-larga.json), [instantánea nvidia-smi](evidencias/gpu-inferencia-larga.json) |
| Gemma 3, CUDA, binario final, 10 capas, KV/contexto/lote iguales | 1800 tokens de prompt, respuesta `Blanca.` de 4 tokens; tiempo de prompt y generación 30,964 s. | [JSON binario final](evidencias/gemma3-cuda-turbo3-final-1800-10capas.json) |
| CUDA sin memoria / aborto | Los fallos no se cuentan como resultados válidos. El binario final con 999 capas abortó aun con lote 128 y ~3263 MiB libres. | [f16, 8192](evidencias/gemma3-cuda-8192.json), [turbo3, lote anterior](evidencias/gemma3-cuda-turbo3-8192.json), [aborto](evidencias/gemma3-cuda-turbo3-8192-10capas.json), [binario final](evidencias/gemma3-cuda-turbo3-final-1800.json) |
| URLs | 22/22 respondieron a HEAD en el momento de la comprobación. | [JSON](evidencias/catalogo-head.json) |
| Identidad de archivos | Metadatos de 22 archivos, publicados por Hugging Face; coincidencia local para Gemma 3 y Llama 3.2 3B. | [JSON de metadatos](evidencias/catalogo-hf-metadatos.json) |
| Catálogo frente a la API de Hugging Face | 22/22 revisiones, tamaños y SHA-256 LFS coinciden; licencias declaradas registradas para revisión. No se descargaron pesos ni se ejecutó inferencia. | [JSON de verificación](evidencias/catalogo-hf-verificacion.json) |
| Archivos locales del catálogo | 22/22 archivos presentes con SHA-256, tamaño y firma GGUF coincidentes. Es verificación de integridad local, no de inferencia. | [JSON local](evidencias/modelos-locales-verificacion.json) |
| Fallos de almacenamiento | ENOSPC real en tmpfs de 1 MiB, directorio de solo lectura y SIGKILL durante la transferencia; no se publicó ningún archivo final. | [JSON de fallos](evidencias/almacenamiento-fallos-2026-12-06.json) |
| T3 CPU automatizado, diecisiete modelos | Gemma 3, Llama 3.2 3B, Qwen 2.5 1.5B, SmolLM2 360M, Qwen Coder 0.5B, Qwen 2.5 0.5B, Llama 3.2 1B, Qwen Coder 1.5B, Qwen 2.5 3B, Phi-4 mini, Qwen3 4B, MiniCPM3 4B, Mistral 7B, Qwen Coder 7B, Gemma 2 9B, Phi-4 14B y CodeLlama 7B, hashes de catálogo, backend AVX2 del paquete, contexto 2048, K/V `f16`, 4 hilos. Dos turnos, UTF-8, proyecto/RAG, `code`, `title` y `plan`; sin U+FFFD. No evalúa calidad ni EOG. | [Gemma 3](evidencias/t3-gemma3-cpu-2026-12-06.json), [Llama 3.2 3B](evidencias/t3-llama-3.2-3b-cpu-2026-12-06.json), [Qwen 1.5B](evidencias/t3-qwen2.5-1.5b-cpu-2026-12-06.json), [SmolLM2](evidencias/t3-smollm2-360m-cpu-2026-12-06.json), [Qwen Coder 0.5B](evidencias/t3-qwen2.5-coder-0.5b-cpu-2026-12-06.json), [Qwen 0.5B](evidencias/t3-qwen2.5-0.5b-cpu-2026-12-06.json), [Llama 1B](evidencias/t3-llama-3.2-1b-cpu-2026-12-06.json), [Qwen Coder 1.5B](evidencias/t3-qwen2.5-coder-1.5b-cpu-2026-12-06.json), [Qwen 3B](evidencias/t3-qwen2.5-3b-cpu-2026-12-06.json), [Phi-4 mini](evidencias/t3-phi4-mini-cpu-2026-12-06.json), [Qwen3 4B](evidencias/t3-qwen3-4b-cpu-2026-12-06.json), [MiniCPM3 4B](evidencias/t3-minicpm3-4b-cpu-2026-12-06.json), [Mistral 7B](evidencias/t3-mistral-7b-cpu-2026-12-06.json), [Qwen Coder 7B](evidencias/t3-qwen2.5-coder-7b-cpu-2026-12-06.json), [Gemma 2 9B](evidencias/t3-gemma2-9b-cpu-2026-12-06.json), [Phi-4 14B](evidencias/t3-phi4-14b-cpu-2026-12-06.json), [CodeLlama 7B](evidencias/t3-codellama-7b-cpu-2026-12-06.json) |
| T3 CPU LFM2.5 8B A1B | Modelo de razonamiento; binario release recompilado, contexto 4096, lote 256, 8 hilos y 1024 tokens. Chat, segundo turno, UTF-8, RAG, `code`, `title` y `plan` correctos; sin marcadores `<think>`; pico RSS del proceso hijo 8,6 GiB. | [JSON](evidencias/t3-lfm2.5-8b-a1b-cpu-2026-12-08.json) |
| T4 parcial CUDA, Qwen 2.5 1.5B | 4 capas GPU, contexto 1024, lote 64, K/V `f16`; T3 completo con backend CUDA y pico RSS del proceso hijo 1,25 GiB. Gemma 3 y Llama 3.2 3B agotaron VRAM con 2 capas. | [Qwen CUDA](evidencias/t3-qwen2.5-1.5b-cuda-4capas-2026-12-06.json), [Gemma OOM](evidencias/cuda-oom-gemma3-2capas-2026-12-06.json), [Llama OOM](evidencias/cuda-oom-llama-3.2-3b-2capas-2026-12-06.json) |
| Marcadores de razonamiento | SmolLM3 3B, Qwen3.5 4B y Qwen3 8B muestran `<think>`; el smoke los rechaza y no se consideran aptos para RF-03. | [SmolLM3](evidencias/marcadores-smollm3-3b-2026-12-06.json), [Qwen3.5](evidencias/marcadores-qwen3.5-4b-2026-12-06.json), [Qwen3 8B](evidencias/marcadores-qwen3-8b-2026-12-06.json) |
| Plantilla manual | DeepSeek Coder 6.7B y CodeLlama 7B no incluyen `chat_template`. CodeLlama pasa T3 con `manual:llama2`; DeepSeek usa `manual:deepseek` pero aún introduce U+FFFD en `code`. | [CodeLlama T3](evidencias/t3-codellama-7b-cpu-2026-12-06.json), [DeepSeek U+FFFD](evidencias/utf8-deepseek-coder-6.7b-2026-12-06.json), [auto DeepSeek](evidencias/incompatible-deepseek-coder-6.7b-2026-12-06.json), [auto CodeLlama](evidencias/incompatible-codellama-7b-2026-12-06.json) |
| `.deb` extraído sin instalar | El ejecutor y el SDD están presentes; el backend CUDA generó con Gemma 3/TurboQuant y el genérico con SmolLM2 135M. Respuestas cortas, sin evaluación de calidad. | [CUDA](evidencias/paquete-cuda-turbo3.json), [CPU genérico](evidencias/paquete-cpu-generico.json) |
| `.deb` reconstruido, reinstalado y probado | `julia-benchmark` del sistema usó el backend AVX2 instalado con Gemma 3 en CPU, contexto 1024, KV `f16`, 34 tokens de prompt y respuesta `Listo.` de 3 tokens. El paquete incluye SDD, plan, manifiesto e informe de integración; sus hashes coinciden con el árbol. El SHA-256 vigente está en el `.sha256` junto al paquete. | [JSON](evidencias/paquete-sdd-2026-12-06.json) |

Las tasas son exploratorias, con un único prompt y diferencias de backend/condiciones entre pruebas; no sirven como clasificación definitiva de modelos ni como comparación controlada CPU/GPU. Los hashes, tiempos y respuestas completas están en cada archivo. El uso de `git_dirty: true` indica que no se trataba de binarios construidos exclusivamente desde el commit base.

Comprobaciones automatizadas de la **primera iteración** (resultados actuales en §12):

| Comprobación | Resultado y alcance |
|---|---|
| `python3 -m unittest discover -s tests` en `la raíz del proyecto` | 103 pruebas, 2 omitidas por dependencias de escritorio; sin fallos. Incluye selección, capas y aborto nativo simulado. |
| `cargo test --locked -- --test-threads=1` en `memvid-agent-core/` | 578 pruebas aprobadas, incluidas 432 de biblioteca y las integraciones; sin GGUF real. La ejecución completa precedió a la fijación definitiva de los hashes; después se ejecutaron los 6 tests del catálogo con los datos definitivos. |
| `cargo test --locked -- --test-threads=1` en `la raíz del proyecto` | 4 pruebas del backend aprobadas con el catálogo definitivo. |
| `cargo +1.100.0 fmt --all -- --check` en ambos crates; `git diff --check` | Sin errores. Se usó `+1.100.0` porque el toolchain `stable` activo no tenía instalado `rustfmt`. |
| `cargo +1.100.0 clippy --locked --lib` en el núcleo | Finalizó correctamente con advertencias existentes, incluidas funciones con demasiados argumentos y simplificaciones de estilo. |
| `python3 -m py_compile` y `bash -n` de los scripts modificados | Sin errores de sintaxis. |
| `dpkg-deb -I`, `sha256sum -c` y extracción temporal | Paquete amd64 construido; metadatos y SHA-256 comprobados, sin instalarlo en el sistema. `dpkg-shlibdeps` emitió advertencias de diversiones de `libc6` del equipo de construcción. |

Se usaron las bibliotecas llama.cpp precompiladas locales para acelerar las pruebas de Rust. El estado de la interfaz gráfica real, voz, instalación limpia y la matriz completa de modelos no se deduce de estas cifras.

## 8. Protocolo reproducible

Compilar el backend adecuado. El ejemplo usa archivos ya descargados; no accede a las conversaciones ni descarga pesos:

```bash
cd JULIA
python3 benchmark_models.py --backend target/debug/julia-backend \
  --model "$HOME/.local/share/julia/models/gemma3-4b.gguf" \
  --context 8192 --batch 128 --max-tokens 64 --threads 4 \
  --gpu-layers 0 --kv-k f16 --kv-v turbo3 \
  --warmup 1 --runs 3 --output benchmark-gemma-cpu.json
```

Para CUDA usar el binario CUDA compilado y `--gpu-layers 999`, o el número de capas deseado; vigilar la VRAM con `nvidia-smi`. En un `.deb` reconstruido el ejecutor se instala como `julia-benchmark`. Cada salida debe tener un nombre nuevo. Ante un fallo, el proceso termina con código no cero y el JSON conserva el error; si hay aborto, revisar `stderr_tail`. `--help` describe los parámetros.

Para una comparación científica: fijar hashes y revisiones, backend y arquitectura, carga del equipo, temperatura, contexto, KV, lote, hilos y prompts; usar al menos un calentamiento y tres repeticiones, idealmente más y en orden alternado; registrar mediana, dispersión y cantidad real de tokens. Añadir un conjunto de preguntas versionado y criterios humanos o automáticos independientes. Medir por separado carga, primer token, prefill, decode y memoria pico antes de publicar conclusiones. No comparar velocidades si el número de tokens/prompt difiere sin explicar la limitación.

La evidencia de esta suite se regenera desde la raíz con
`python3 scripts/ci/record_julia_evidence.py`. Ejecuta las suites, escribe los
logs y el manifiesto con hashes de fuentes y códigos de salida; no descarga
modelos. Es una herramienta de mantenimiento, no un paso de CI: revisar el diff
y no interpretar el manifiesto como certificación de los 22 modelos.

## 9. Plan priorizado

| Prioridad | Trabajo y entregable | Cierre verificable |
|---|---|---|
| P0 | Contrastar los 22 archivos frente a revisiones, tamaños y hashes y revisar licencias. La unificación de descargas ya está implementada (§5.5); metadatos HF y 22 archivos locales son 22/22; ENOSPC real, solo lectura y SIGKILL están probados. | Faltan fsync fallido, corte de alimentación, filesystem remoto, revisión legal y pruebas en otras máquinas. |
| P0 | Convertir fallos de carga, CUDA y abortos en diagnósticos visibles y recuperables; exponer contexto/lote/capas. | Tests con memoria insuficiente y aborto simulado; mensaje y reintento sin perder la conversación. |
| P0 | Matriz real de 22 modelos y plantillas contra sus referencias originales; etiquetar estados `verificado`, `no probado` e `incompatible`. | T3 en CPU suficiente y T4 por GPU compatible, evidencias por hash, sin marcadores ni datos perdidos. |
| P1 | Presupuesto de RAM/VRAM y elección explícita de contexto, capas y lote en GTK. | Previsión frente a uso real con margen documentado; nunca reducir o cambiar backend sin informar. |
| P1 | Medir prefill, primer token, decode, carga y memoria pico; CSV/JSON y conjunto de prompts versionado. | Repeticiones y errores trazables; cálculos contrastados con llama.cpp. |
| P1 | Confirmar en remoto los nuevos pasos JULIA de GitHub/Gitea; añadir empaquetado y smoke opcional con GGUF fijados. | Python y backend añadidos; falta ejecución remota, empaquetado automático y GPU con runner apropiado. |
| P2 | Mejoras de RAG y recuperación, robustez de voz, Wayland y gestión de conversaciones. | Evaluación independiente con datos y criterios por funcionalidad. |
| P2 | Revisar seguridad de herramientas, URL y redirecciones, y límites del sandbox ante contenido no confiable. | Revisión y pruebas específicas; no extrapolar las pruebas funcionales a una auditoría de seguridad. |

## 10. Riesgos y límites pendientes

- Las plantillas de llama.cpp se detectan por patrones; modelos nuevos, conversiones antiguas sin metadatos y roles de herramientas requieren pruebas específicas. El modo manual puede producir salida incorrecta si se elige mal.
- La generación acumulaba fragmentos token a token y sustituía caracteres UTF-8 partidos por U+FFFD. Se corrigió acumulando bytes y decodificando al final; los T3 de Gemma 3, Llama 3.2 3B y Qwen 2.5 1.5B devuelven `pingüino, ñandú, 日本語`. Queda probar emojis, secuencias divididas en herramientas y modelos no locales.
- Qwen3.5 4B, SmolLM3 3B y Qwen3 8B emiten bloques `<think>` visibles. El motor retira bloques cerrados y el smoke rechaza los restantes, pero estos modelos aún fallan por bloques sin cerrar o por el límite de `title`; no se consideran aptos para RF-03.
- Los resultados `ready` no prueban calidad, carga total de capas a GPU, compatibilidad multimodal ni comportamiento de contextos llenos.
- Configuraciones antiguas o modelos personalizados sin hash siguen usando una comprobación de cuatro bytes, que no detecta un GGUF truncado que conserve la cabecera. Los hashes publicados y los 22 archivos locales se verificaron, y ENOSPC/solo lectura/SIGKILL están probados; faltan fsync fallido, corte de alimentación, filesystem remoto y otras máquinas.
- La búsqueda RAG es por palabras; su calidad y la del agente de herramientas no se infieren del benchmark de completado. Los comandos locales y accesos web requieren una revisión de seguridad propia.
- El cambio está en el código fuente: hay que reconstruir binarios y paquete y
  reiniciar JULIA para utilizarlo. En este equipo se reconstruyó e instaló el
  paquete; otras instalaciones y la configuración del usuario no se actualizan
  automáticamente.

## 11. Referencias técnicas primarias

- [Ejemplo oficial de aplicación de plantillas con metadatos del modelo](https://github.com/ggml-org/llama.cpp/blob/master/examples/simple-chat/simple-chat.cpp).
- [Reconocedor y plantillas de llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-chat.cpp); la versión efectiva es la incluida en este repositorio.
- [Código del catálogo](../memvid-agent-core/src/models_catalog.json), [carga](../memvid-agent-core/src/models.rs) y [configuración](../memvid-agent-core/src/config.rs).

## 12. Continuación del SDD: entregables y trazabilidad

La segunda iteración aborda RF-07 y la base de CI de T0/T1/T2. El
[plan detallado de pruebas y aceptación](PLAN-PRUEBAS-Y-TRAZABILIDAD.md) identifica
casos, condiciones y límites; el [informe de ejecución](evidencias/continuacion-sdd-verificacion.json)
registra comandos, códigos de salida, duración y hashes de fuentes/logs. Los
resultados anteriores de inferencia se mantienen como históricos. Además se ha
[repetido el smoke de Gemma 3 en CPU](evidencias/continuacion-gemma3-cpu-turbo3.json)
con el binario debug recién compilado: contexto 8192, lote 128, K=`f16`,
V=`turbo3`, 34 tokens de prompt y respuesta `Listo.` de 3 tokens. El hash del GGUF
coincide con el catálogo. Es un smoke de carga/generación; no llena el contexto ni
mide rendimiento comparable con los binarios release anteriores.

| Comprobación de esta iteración | Resultado | Evidencia |
|---|---|---|
| Suite completa del motor | 595 aprobadas, incluidas 449 de biblioteca; 17 pruebas nuevas | [Log](evidencias/continuacion-sdd/motor-tests.log) |
| Backend JULIA | 4 aprobadas | [Log](evidencias/continuacion-sdd/julia-tests.log) |
| Python JULIA | 107 ejecutadas, 2 omitidas, ningún fallo | [Log](evidencias/continuacion-sdd/python-tests.log) |
| T3 CPU real, dieciocho modelos | Dos turnos, UTF-8, RAG, code/title/plan; sin U+FFFD | [Gemma 3](evidencias/t3-gemma3-cpu-2026-12-06.json), [Llama 3.2 3B](evidencias/t3-llama-3.2-3b-cpu-2026-12-06.json), [Qwen 1.5B](evidencias/t3-qwen2.5-1.5b-cpu-2026-12-06.json), [SmolLM2](evidencias/t3-smollm2-360m-cpu-2026-12-06.json), [Qwen Coder 0.5B](evidencias/t3-qwen2.5-coder-0.5b-cpu-2026-12-06.json), [Qwen 0.5B](evidencias/t3-qwen2.5-0.5b-cpu-2026-12-06.json), [Llama 1B](evidencias/t3-llama-3.2-1b-cpu-2026-12-06.json), [Qwen Coder 1.5B](evidencias/t3-qwen2.5-coder-1.5b-cpu-2026-12-06.json), [Qwen 3B](evidencias/t3-qwen2.5-3b-cpu-2026-12-06.json), [Phi-4 mini](evidencias/t3-phi4-mini-cpu-2026-12-06.json), [Qwen3 4B](evidencias/t3-qwen3-4b-cpu-2026-12-06.json), [MiniCPM3 4B](evidencias/t3-minicpm3-4b-cpu-2026-12-06.json), [Mistral 7B](evidencias/t3-mistral-7b-cpu-2026-12-06.json), [Qwen Coder 7B](evidencias/t3-qwen2.5-coder-7b-cpu-2026-12-06.json), [Gemma 2 9B](evidencias/t3-gemma2-9b-cpu-2026-12-06.json), [Phi-4 14B](evidencias/t3-phi4-14b-cpu-2026-12-06.json), [CodeLlama 7B](evidencias/t3-codellama-7b-cpu-2026-12-06.json) |
| T4 parcial CUDA | Qwen 2.5 1.5B con 4 capas completó T3; Gemma 3 y Llama 3.2 3B fallaron con OOM a 2 capas | [Qwen CUDA](evidencias/t3-qwen2.5-1.5b-cuda-4capas-2026-12-06.json), [Gemma OOM](evidencias/cuda-oom-gemma3-2capas-2026-12-06.json), [Llama OOM](evidencias/cuda-oom-llama-3.2-3b-2capas-2026-12-06.json) |
| Formato de ambos crates y `git diff --check` | Sin errores | [Informe](evidencias/continuacion-sdd-verificacion.json) |
| Clippy de biblioteca | Código 0; permanecen advertencias ajenas a esta descarga | [Log](evidencias/continuacion-sdd/motor-clippy.log) |
| Compilación debug y Gemma 3 real | Carga y respuesta correctas en CPU con TurboQuant | [JSON](evidencias/continuacion-gemma3-cpu-turbo3.json) |
| Documentación, evidencias y YAML | Validación local; no ejecución remota de workflows | [Informe documental](evidencias/continuacion-sdd-documentacion.json) |

La cobertura de descarga incluye ENOSPC inyectado y cancelación controlada, no
una partición físicamente llena ni un corte de alimentación. Ninguna de estas
cifras certifica la compatibilidad completa de los 22 modelos.

El `.deb` de `dist/sdd-modelos-final/` se reconstruyó en esta sesión con los
backends genérico, AVX2 y CUDA y se reinstaló en este equipo. Incluye el SDD, el
plan, el manifiesto y el informe de integración con hashes coincidentes; su smoke
con el ejecutable del sistema y Gemma 3 está en §7. El SHA-256 vigente figura en
`julia-voz_0.1.4_amd64.deb.sha256` junto al paquete. Las bibliotecas CUDA se
declaran como `Suggests`; si JULIA detecta NVIDIA y faltan, ofrece instalarlas
con `pkexec` desde la interfaz. Esto no certifica los 22
modelos ni sustituye las pruebas en otras instalaciones. Los nuevos pasos de CI
no se han ejecutado en GitHub ni Gitea desde esta sesión.

## 13. Integración en la verificación del repositorio

`./scripts/ci/verify.sh`, desde la raíz, incluye ahora metadata bloqueada, formato,
tests del backend JULIA y su suite Python. `check-docs.sh` ejecuta
`check_docs.py`, que comprueba archivos requeridos y enlaces; busca secretos solo
en archivos versionados; valida la estructura YAML y la presencia de pasos y
dependencias JULIA en los dos workflows; importa `check_sdd.py` para validar el
esquema del catálogo (identificadores únicos, URL de Hugging Face con revisión
fija y archivo GGUF, SHA-256 único y completo, tamaño, contexto y plantilla
`auto`), los hashes de los logs históricos, los casos de integración, la matriz
de 22 modelos, la evidencia del catálogo frente a Hugging Face, la correspondencia
de licencias, la evidencia T3 (acciones, tres turnos, UTF-8 y hashes) y la
presencia de RF-01…RF-11 tanto en el SDD como en el plan; y
revisa la sintaxis de los scripts de empaquetado y `git diff --check`. Además
ejecuta el auto-test del validador, que debe aceptar el estado actual y rechazar
nueve fallos inyectados: log alterado, matriz obsoleta, licencia obsoleta, URL
sin revisión, ID duplicado, requisito ausente, manifiesto incompleto, evidencia
huérfana y T3 fallido. También comprueba el esquema del
manifiesto y que cada archivo de evidencia esté referenciado por el SDD, el plan
o un log del manifiesto. En CI se instala `python3-yaml`; si no está disponible,
la estructura de los workflows se comprueba de forma textual. Los workflows de
verificación de GitHub y Gitea (`verify.yml`) ejecutan `scripts/ci/verify.sh`,
que incluye `check-docs.sh` y `check_sdd.py --strict-sources`, de modo que el
paquete no se publica si falla el catálogo, la evidencia o la propia
documentación, ni si el código cambió sin regenerar la evidencia. Los workflows
de empaquetado (`package.yml`) compilan los backends CPU, preparan Vosk y
generan el `.deb`; GitHub lo adjunta además a la release de cada tag `v*`. `crear-deb.sh` comprueba además que el `.deb` contiene el SDD, el
plan, el manifiesto, el informe de integración, `julia-benchmark`, `julia-smoke`
y `julia.py`.
`scripts/ci/check_deb_sdd.py` verifica sin `sudo` el SHA-256, la extracción, los
documentos, evidencias, `julia.py` y catálogo frente al árbol, y que los
backends incluidos sean ELF presentes;
`--installed` compara `/usr`. `verify.sh` lo ejecuta si se define `JULIA_DEB` o
`JULIA_DEB_INSTALLED=1`. El smoke con un modelo real sigue siendo manual.

```bash
python3 scripts/ci/check_sdd.py
python3 scripts/ci/check_sdd.py --strict-sources
python3 scripts/ci/check_sdd.py --self-test
python3 scripts/ci/check_sdd.py --self-test --json > /tmp/integracion-sdd.json
python3 scripts/ci/check_deb_sdd.py
python3 scripts/ci/check_deb_sdd.py --installed
```

El comando `--self-test --json` no debe redirigirse directamente sobre
`docs/evidencias/integracion-sdd-checks.json`: el auto-test copia el
directorio de evidencias y necesita ese archivo ya escrito. Mover el resultado
temporal al destino solo después de comprobarlo.

`check_sdd.py` informa de cuántas fuentes registradas cambiaron desde la
evidencia. Ese drift no invalida la evidencia histórica, pero
`--strict-sources` falla si existe. Úsalo en una compilación de release cuyas
evidencias se acaban de regenerar con `record_julia_evidence.py`.

La integridad histórica se comprueba sin exigir que el código actual conserve
los hashes de una versión anterior. Los cambios nuevos deben pasar las suites
actuales; la matriz no convierte un modelo pendiente en certificado. El control
no descarga pesos ni ejecuta inferencia. PyGObject/GTK 3 son necesarios para la
suite Python del verificador completo.

## 14. Ajustes de inferencia en GTK (RF-06, P1)

Configuración ofrece una sección desplegable con contexto (128–1048576 tokens),
lote (1–2048, nunca mayor que el contexto) y capas GPU solicitadas (0–999).
Son límites de entrada de la interfaz, no garantías de capacidad del modelo ni
del equipo. Se guardan con escritura atómica y se reinicia el motor si cambian.
El contexto y las capas se guardan en `model`; el lote en
`julia_inference.n_batch`. El núcleo conserva este último campo cuando actualiza
los lenguajes instalados. Las configuraciones anteriores siguen siendo válidas.

CPU fuerza cero capas GPU. En CUDA se usan las capas guardadas; `MODEL_CTX`,
`ATEN_N_BATCH` y `JULIA_N_GPU_LAYERS` explícitos en el entorno mantienen prioridad.
La interfaz informa de esa prioridad. No se calcula aún la memoria necesaria ni
se garantiza que el contexto configurado quepa. Los tipos KV siguen en config.json.

Se prueban persistencia, preservación de identidad y configuración ajena, valores
inválidos, fallo de escritura, prioridad del entorno y conservación del lote por
Rust. Evidencias: [Python](evidencias/ajustes-inferencia-tests.log),
[Rust](evidencias/ajustes-inferencia-rust.log) y
[backend](evidencias/ajustes-inferencia-backend.log). Se reconstruyó el paquete
y se probó el ejecutable instalado; no se realizó una sesión GTK manual.
