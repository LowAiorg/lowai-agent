# SDD · Menor latencia de inferencia OpenCL para MoE de 7–8B en Julia

**12 de diciembre de 2026 · Diseño, implementación y medición en la UHD 620**

**Decisión propuesta.** Empezar por retirar de la ruta interactiva la espera de CPU tras cada kernel y medir en Julia. A continuación, reducir el trabajo para el primer texto visible reutilizando el prefijo y agrupando el cálculo de expertos durante la lectura del prompt. Para acelerar los tokens siguientes, priorizar la salida Q6_K y las proyecciones de LFM2.5, y la atención con contexto largo de OLMoE. Conservar la CPU cuantizada como alternativa medible en la misma máquina.

El caso de uso es una conversación local, una secuencia y un usuario. El objetivo principal es el tiempo desde **Enviar** hasta que se ve texto útil. El segundo es la pausa entre tokens con el modelo caliente. El prefill procesa la entrada y produce los logits para elegir el primer token. La generación incremental (decode) usa la caché para obtener los siguientes. Se mantienen los mismos pesos, expertos seleccionados, historial, plantilla, límites, muestreo y reglas de parada. Se excluyen del diseño base la poda de expertos, la reducción de contexto y los cambios de respuesta para recortar tiempos.

| Prioridad | Hallazgo en la copia local | Primera prueba que decide |
|---|---|---|
| P0 · Integración | Julia espera cada lanzamiento con el perfilado por defecto. El banco lo desactiva. | **Medido:** Julia usa perfilado desactivado y decode `sg` desde el 12 dic. |
| P1 · Conversaciones | Ante una divergencia parcial del historial se pierde todo el prefijo en GPU. | **Implementado:** instantáneas de turno por conversación; medido en CPU y OpenCL. |
| P1 · Lectura del prompt | Desde tres tokens nuevos el router vuelve a CPU en cada capa MoE y se lanzan cinco kernels por experto utilizado. | **Implementado:** prefill agrupado por experto; 2832 → 1111 lanzamientos y −22 % de prefill. |
| P1 · Generación | La selección de expertos de un token ya se hace en GPU. Julia y el banco eligen distintas variantes de multiplicación. | Probar subgrupos por operación y retirar inicializaciones redundantes donde se pruebe la escritura completa. |
| P2 · Contexto | A 2.048 posiciones la caché de claves y valores FP32 ocupa 48 MiB en LFM y 512 MiB en OLMoE. | **Implementado:** atención flash SG32 en f32, f16 y KV cuantizada. F16 empata o gana ligeramente en prefill largo y sigue algo peor en contexto 512; q8_0/q4_0 funcionan pero son más lentos en la UHD 620. F32 es el valor por defecto. |
| P3 · Condicional | CPU y GPU comparten memoria y potencia. La generación especulativa añade verificación y restauración. | **Implementado como modo experimental:** 230M → 1.2B es correcto pero no acelera por baja aceptación. El forward DSpark del 8B ejecuta con objetivo CPU u OpenCL, reproduce el texto greedy y tampoco acelera; falta el draft en OpenCL. |

[Estado del repositorio](#estado) · [Datos del modelo](#modelos) · [Costes](#costes) · [Ruta de Julia](#ruta) · [Diseño](#diseno) · [Validación](#validacion) · [Entrega](#entrega)

## Medición inicial en la UHD 620

El 12 de diciembre se descargó y verificó LFM2.5-8B-A1B Q4_K_M
(`4923ec14f06b…`, revisión `49c1483`) y se ejecutó con `julia-inference-engine`
en la UHD 620, contexto 512, 16 tokens de salida y una frase breve. Dos
repeticiones por variante:

| Variante | Carga (s) | Primer fragmento / prefill (s) | Generación 16 tokens (s) |
|---|---:|---:|---:|
| **Base: genérica, T4, KV f32** | **2,7** | **3,50** | **1,99** |
| Expertos Intel | 4,6 | 11,32 | 3,43 |
| Reutilización T8 | 4,5 | 3,85 | 2,39 |
| Reutilización T1 | 4,4 | 5,88 | 2,38 |
| KV f16 | 3,6 | 3,54 | 1,89 |
| Lote 64 | 2,6 | 3,61 | 1,75 |
| Lote 32 | 3,5 | 4,38 | 2,18 |

La ruta genérica con T4 y lote 128 es la mejor en esta GPU. Los kernels Intel de
expertos fueron unas tres veces más lentos en prefill. T8, T1 y los lotes 64/32
no mejoran. KV f16 queda empatado en prefill y no se adopta. Se confirma el P0:
Julia ya usa perfilado desactivado y decode por subgrupos. Evidencia:
[gpu-moe-2026-12-12.json](evidencias/gpu-moe-2026-12-12.json).

## Prefill MoE agrupado

La ruta agrupada mantiene el router en CPU y construye una lista plana de
asignaciones ordenada por experto, otra ordenada por token y un índice de bloques
de cuatro tokens. Tres kernels por capa sustituyen los lanzamientos por experto:

1. `moe_grouped_gate_up_act_q4k` calcula gate, up y activación.
2. `moe_grouped_down_q4k/q6k` escribe la salida parcial por asignación.
3. `moe_grouped_reduce_f32` suma las K asignaciones de cada token en el orden de
   experto de la ruta anterior.

Se activa para gate/up Q4_K y down Q4_K/Q6_K cuando el bloque tiene tres o más
tokens. El resto conserva el camino por experto.

| Medición | Por experto | Agrupado |
|---|---:|---:|
| Lanzamientos de kernel | 2.832 | **1.111** |
| Prefill, 3 pares alternos | 4,17 s | **3,27 s** |
| Generación, 16 tokens | 2,51 s | **2,44 s** |
| Texto con 16 tokens | idéntico | idéntico |
| Texto con 64 tokens | idéntico | idéntico |

La reducción de lanzamientos es del 61 % y el prefill baja alrededor del 22 %.
La misma ruta se validó con OLMoE-1B-7B-0125 (64 expertos, 8 activos): mismo
texto y prefill 2,75 s frente a 3,55 s de la ruta por experto (~23 % menos).
Una variante T8 del gate/up agrupado (`JULIA_OPENCL_MOE_T8=1`) quedó en 3,20 s
frente a 2,93 s de T4; se conserva solo como control opt-in. Separar gate y up
en dos kernel T8 (`JULIA_OPENCL_MOE_T8_SPLIT=1`) dio 3,60 s, también peor. La
ruta T4 fusionada sigue siendo la predeterminada. Evidencia:
[gpu-moe-agrupado-2026-12-12.json](evidencias/gpu-moe-agrupado-2026-12-12.json).

## Atención flash de contexto largo

La ruta `attention_flash_f32_sg` sustituye la reducción local por una reducción
de subgrupo de 32 lanes. Cada subgrupo calcula el producto de una posición y la
workgroup combina dos o cuatro parciales con dos buffers locales alternos, lo
que deja una barrera por posición en vez de nueve.

| Medición | Antes | Después |
|---|---:|---:|
| Atención, 168 llamadas | 7,57 s | **3,45 s** |
| Tiempo de dispositivo total | 13,86 s | **10,49 s** |
| Span de la traza | 16,57 s | **13,17 s** |

El texto generado y los escenarios de rewind/memoria no cambian. La ruta
anterior se conserva para KV f16/cuantizada y dispositivos sin subgrupos de 32.
Evidencia: [gpu-attention-sg-2026-12-12.json](evidencias/gpu-attention-sg-2026-12-12.json).

<a id="estado"></a>

## 1. Qué está actualizado y qué se ha analizado

La consulta a GitHub del 12 de diciembre confirmó que `origin` apunta a `lordpietre/julia`, que redirige a [LowAiorg/julia](https://github.com/LowAiorg/julia). La rama predeterminada es `main`. Antes de integrar el motor, el `HEAD` local, la referencia local `origin/main` y la punta remota coincidían en [fe7bdf6caaf4946ab7331eae115251b92a9a09e9](https://github.com/LowAiorg/julia/commit/fe7bdf6caaf4946ab7331eae115251b92a9a09e9), del 9 de diciembre a las 03:41:58 en Madrid. GitHub devolvió `identical`, 0 por delante y 0 por detrás. El árbol de ese commit en ambos lados es `8bf93d55b6b959b1a1915eb6b2aa1c61529b55d6`.

**Estado previo a la integración.** Ese commit por sí solo no contiene el motor. Antes de este documento había 31 archivos modificados, 1 eliminado (`instalar-qt-intelhd.sh`), 170 sin seguimiento y ninguno preparado. De ellos, 157 sin seguimiento corresponden al motor integrado. El [CMake publicado](https://github.com/LowAiorg/julia/blob/fe7bdf6caaf4946ab7331eae115251b92a9a09e9/qt/engine/CMakeLists.txt) admite un motor externo opcional mediante `JULIA_IH_ENGINE_DIR`. La copia de trabajo admitía `JULIA_INFERENCE_ENGINE_DIR`. Tras la integración, el [CMake de Julia](../qt/engine/CMakeLists.txt#L1) compila directamente el árbol incluido en el repositorio. La integración, las instantáneas de conversación y el prefill MoE agrupado ya están implementados; la atención larga y la generación especulativa siguen pendientes. [ORIGIN](../qt/third_party/inference-engine/ORIGIN) declara la revisión local `61a1f355bb49fc3fb66fd9319b0793e9b10e405f` de `intelhd-ia`. No se verificó su equivalencia con una rama externa de ese proyecto.

El análisis se refiere a la copia de trabajo examinada el 12 de diciembre. Los enlaces relativos identifican la implementación incluida en Julia. Huellas SHA-256 de las cuatro piezas principales, con rutas del motor relativas a `qt/third_party/inference-engine/`.

| Archivo | SHA-256 observado |
|---|---|
| [qt/engine/ih_session.cpp](../qt/engine/ih_session.cpp#L470) | `9dbccdde34d2f103f07a3293bb98881f881c5108dddcf61e988a1c55df0b558f` |
| [src/gpu_model.cpp](../qt/third_party/inference-engine/src/gpu_model.cpp#L2726) | `0e6a618d93953fe16b3b1b0c74df99b914838e55e292260647509128c608ca1d` |
| [src/opencl_runtime.cpp](../qt/third_party/inference-engine/src/opencl_runtime.cpp#L583) | `3615e19b6958ee6d189c5a05537eb1bf4198bc9b5f0c3f08cd286629bca018a5` |
| [kernels/gen9/llama_ops.cl](../qt/third_party/inference-engine/kernels/gen9/llama_ops.cl#L4913) | `038dd09bc373ae9adec0b880592138168ef50c76a09785b0b588821f7bd10e5e` |

### 1.1 Equipo y alcance de la evidencia

Inspección de solo lectura con `clinfo --raw` y datos del sistema. Core i5-8265U, Intel UHD Graphics 620 (8086:3ea0), controlador 24.35.030872, 24 unidades de cómputo, grupos de hasta 256 elementos, 64 KiB locales y alineación base de 128 bytes. Se anuncian subgrupos 8, 16 y 32, `cl_khr_subgroups`, `cl_intel_required_subgroup_size` y `cl_khr_fp16`. La GPU no anuncia `cl_khr_command_buffer` ni `cl_khr_integer_dot_product`. Las extensiones de la plataforma CPU PoCL pertenecen a otro dispositivo.

Hay 22,84 GiB de RAM física visible y la GPU informa de 21,03 GiB de memoria global **compartida**. Sumar ambas cifras duplicaría capacidad. El límite por asignación es 4.294.959.104 bytes. Un GGUF de más de 4 GiB puede caber dividido por tensor. Verificar también el objetivo de cuatro núcleos y 8 GB del [SDD maestro](SDD-MAESTRO.md) con el escritorio y la aplicación abiertos.

| Evidencia existente | Qué permite concluir |
|---|---|
| [Tres turnos generativos OpenCL y uno directo](evidencias/latencia-opencl-2026-12-09.jsonl) | LFM2.5-230M registró el primer fragmento en 0,801 / 0,344 / 0,352 s para 97 / 21 / 21 tokens nuevos. Casi todo fue prefill. La respuesta «Entendido.» también aparece ante una petición de redactar una frase. La meta de 1 s del perfil rápido y la respuesta directa no sirven de referencia para 8B. |
| [Prueba T3 de LFM2.5-8B](evidencias/t3-lfm2.5-8b-a1b-cpu-2026-12-08.json) | Usó `julia-backend` en CPU, 8 hilos, contexto 4.096 y KV FP16. Sigue pendiente validar el binario `julia-inference-engine` con este GGUF en OpenCL. |
| [Comparación previa de UHD 620](../qt/third_party/inference-engine/docs/RENDIMIENTO_COMPARADO_20261201.md#L40) | Para OLMoE Q4_K_M se registraron 18,08 / 11,13 tok/s en prefill / generación con ihengine, 37,47 / 7,90 con llama.cpp OpenCL y 79,67 / 24,09 con llama.cpp CPU. Una repetición, 32 tokens de entrada, 4 de salida, prompts distintos, controlador anterior. Otro ensayo T4 pasó de 16,65 a 22,14 en prefill. Son indicios para elegir experimentos. |

No había una copia de estos dos MoE entre los modelos locales de Julia revisados. Se inspeccionaron cabeceras públicas, sin cargar pesos completos, compilar el motor ni ejecutar inferencia. Las cantidades derivadas que siguen son cálculos estáticos. Los umbrales posteriores son propuestas de aceptación.

<a id="modelos"></a>

## 2. Dos MoE de tamaño parecido con comportamientos distintos

Se toma [LFM2.5-8B-A1B del catálogo](../memvid-agent-core/src/models_catalog.json#L173) como objetivo de producto y OLMoE-1B-7B-0125-Instruct como control técnico externo. Ambos activan un octavo de los expertos por capa. El resto de los componentes cambia cuánto trabajo supone cada token. Las [especificaciones de LiquidAI](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B) y el [estudio de OLMoE](https://arxiv.org/abs/2409.02060) describen las respectivas familias.

| Propiedad | [LFM2.5 · configuración](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B/blob/main/config.json) | [OLMoE · configuración](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct/blob/main/config.json) |
|---|---|---|
| Parámetros totales / activos aproximados | 8,3B / 1,5B | 7B / 1B |
| Anchura D y bloques | 2.048, 24 bloques | 2.048, 16 bloques |
| Red de expertos | 2 FFN densas iniciales de 7.168, luego 22 MoE con 4 de 32, anchura F = 1.792 | 16 MoE con 8 de 64, F = 1.024 |
| Atención | 6 GQA, 32 cabezas Q y 8 KV de 64. Capas 2, 6, 10, 14, 18 y 21 desde cero | 16 capas, 16 cabezas Q y 16 KV de 128 |
| Otra memoria | 18 convoluciones causales cortas de 3 posiciones, historial de 2 | Sin estado convolucional |
| Normalización de Q y K | Por cabeza antes de RoPE NeoX | Vector completo antes de RoPE NeoX |
| Salida | 128.000 filas Q6_K compartidas con la entrada | 50.304 filas Q6_K, entrada Q4_K separada |
| Contexto | 128.000 en cabecera, 8.192 recomendados en Julia | 4.096 en cabecera |

**Contrato del router.** Conservar el orden descendente y, en empate, el identificador de experto menor. En LFM, calcular `p = sigmoid(logit)`, elegir por `p + exp_probs_b.bias` y normalizar únicamente las probabilidades `p` elegidas. En OLMoE, aplicar softmax estable sobre los 64 y conservar los pesos originales de los ocho elegidos, sin renormalizarlos. Mantener el router en FP32. Cubrir también la normalización por cabeza frente a la global. Véanse [lectura de arquitectura](../qt/third_party/inference-engine/src/architecture.cpp#L300), [validación de tensores](../qt/third_party/inference-engine/src/architecture.cpp#L1015) y [ruta de expertos](../qt/third_party/inference-engine/src/gpu_model.cpp#L2726).

### 2.1 Cómo se identificaron los pesos

Se leyó en memoria el rango HTTP `bytes=0-8388607` de cada revisión, con respuesta 206. En GGUF v3 se recorren metadatos y descriptores de los tensores, hasta el byte anterior al inicio del relleno de alineación. La última columna permite comprobar esa lectura sin transferir los pesos completos.

| GGUF Q4_K_M fijado por revisión | Bytes del archivo | Tensores / bytes de cabecera leídos hasta el último descriptor | SHA-256 de esos bytes |
|---|---:|---:|---|
| [LiquidAI · revisión 49c1483](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/blob/49c14831707011e64d70b2ebd8462ba08d608434/LFM2.5-8B-A1B-Q4_K_M.gguf) | 5.155.564.768 | 256 / 8.238.549 | `c2b46daa70e48e1221e18383b82282782a589d132d483b1849bec9b951d51f71` |
| [AllenAI · revisión 1f84a9c](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct-GGUF/blob/1f84a9c70672fc6099788682658ba4f71c649f64/OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf) | 4.213.512.192 | 195 / 1.781.729 | `010d67485d3fb5d23eeda87cca25954e6d099c9d58600b71ce1043119de91023` |

Las huellas completas publicadas para validar una futura ejecución son `4923ec14f06b968b74d663e5949867d2d9c3bf13a20b8be1a9f9af39989b2bb0` en [LFM](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/blob/main/LFM2.5-8B-A1B-Q4_K_M.gguf) y `4ddc0e53159ed512b8dd67914a66e27bc618f694672ba43a9a0454eabd9c684f` en [OLMoE](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct-GGUF/blob/main/OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf). Queda pendiente su comprobación sobre ficheros completos. Distinguir la edición 0125 de la 0924 de algunas pruebas del motor.

Los descriptores de ambos archivos muestran `gate_exps` y `up_exps` en Q4_K. En `down_exps` hay Q6_K en las capas 2, 5, 8, 11, 14, 17, 20, 21, 22 y 23 de LFM y 0, 1, 4, 7, 10, 13, 14 y 15 de OLMoE. El resto usa Q4_K. Las proyecciones de entrada y salida de las convoluciones son Q4_K. Elegir el kernel según **el tensor y la capa**. El sufijo del archivo por sí solo llevaría a calcular mal tamaño y acceso.

<a id="costes"></a>

## 3. Presupuesto de memoria y trabajo por token

### 3.1 Pesos residentes y pesos recorridos

Para cada descriptor se multiplica el número de bloques por su tamaño de almacenamiento. [La tabla GGML local](../qt/third_party/inference-engine/src/ggml_types.cpp#L21) asigna 144 bytes a cada 256 pesos Q4_K y 210 a cada 256 Q6_K. Sean `W` la suma de tensores, `X` los tres conjuntos de pesos expertos, `K` los expertos activos y `E` los disponibles por capa. Para un paso de generación que proyecta una fila de logits, el recorrido ideal de pesos es `W − X + X·K/E − entrada_separada + una_fila_de_entrada`. La entrada compartida de LFM ya cuenta como proyección completa.

| Magnitud | LFM | OLMoE |
|---|---:|---:|
| W, pesos residentes | 4.908,87 MiB | 4.016,62 MiB |
| X, todos los expertos | 4.446,75 MiB | 3.720,00 MiB |
| Expertos activos por paso | 555,84 MiB (54,6 %) | 465,00 MiB (65,8 %) |
| Proyección de salida Q6_K | 205,08 MiB (20,1 %) | 80,60 MiB (11,4 %) |
| Resto, incluida una fila de entrada | 257,05 MiB | 160,76 MiB |
| **Pesos lógicos por paso** | **1.067.416.976 B ≈ 1.017,97 MiB** | **740.666.496 B ≈ 706,35 MiB** |

La fila de entrada mide 1.680 / 1.152 bytes respectivamente. En OLMoE se excluyen primero 57.950.208 bytes de la tabla de entrada. La mayor matriz individual mide 205,08 / 105,00 MiB. Agrupar todos los pesos en un solo búfer superaría el límite del equipo en LFM.

Estos porcentajes describen **bytes lógicos**. La fracción del tiempo de GPU de cada operación sigue sin medir. Cachés, relecturas, alineación, descompresión, activaciones y sincronización pueden alterar el coste real. A modo de dimensionamiento, 15 tok/s exigirían recorrer 16,01 / 11,11 GB/s decimales de pesos. Sumando una lectura de toda la KV FP32 a 2.048 posiciones serían 16,77 / 19,16 GB/s. GQA puede releer cada par KV por cabeza Q. Medir el ancho de banda sostenido con los mismos tamaños y patrones antes de fijar una meta de tok/s.

Una vez medido el reparto, acotar cada propuesta mediante `1 / (1 − f + f/s)`, donde `f` es la fracción de tiempo de pared atribuible al tramo y `s` su aceleración aislada. Por ejemplo, si los expertos consumieran la mitad del tiempo y se duplicara su velocidad, el límite conjunto sería 1,33×. No sustituir `f` por el porcentaje de bytes.

### 3.2 KV, temporales y carga

Por posición, `KV = 2 × capas_de_atención × cabezas_KV × dimensión × bytes_por_elemento`. En FP32 son 24 KiB para LFM y 256 KiB para OLMoE. El [formato Q8_0 de la caché](../qt/third_party/inference-engine/src/kv_cache.cpp#L185) usa 36 bytes por 32 valores. Los tamaños siguientes son capacidades contiguas en MiB, en orden **FP32 / FP16 / Q8_0**.

| Posiciones | LFM | OLMoE |
|---:|---:|---:|
| 512 | 12 / 6 / 3,375 | 128 / 64 / 36 |
| 2.048 | 48 / 24 / 13,5 | 512 / 256 / 144 |
| 4.096 | 96 / 48 / 27 | 1.024 / 512 / 288 |
| 8.192 | 192 / 96 / 54 | Fuera del contexto declarado |

**Dónde cambia la prioridad.** Si se leyera la KV FP32 una sola vez por paso, sus bytes igualarían a los de todos los pesos activos hacia la posición 2.825 en OLMoE, frente a la 43.433 en LFM. El primer cruce cae dentro del contexto de uso. El segundo queda muy lejos de las 8.192 posiciones recomendadas. En LFM solo las proyecciones de las 18 convoluciones suman 162 MiB por paso. Junto con la salida representan 367,08 MiB, el 36,1 % del recorrido lógico de pesos. Estas cifras orientan la elección de pruebas y no fijan el punto de cruce del tiempo de ejecución.

Con lote máximo de 128, atención Flash y contexto 2.048 FP32, el [estimador actual](../qt/third_party/inference-engine/src/plan.cpp#L304) añade temporales de 100 / 39,56 MiB y 256 MiB de reserva. Resultan **5.312,87 / 4.824,18 MiB**. Es una previsión de admisión. Verificar por separado memoria física, asignaciones del controlador, páginas de archivo, pico de carga, presión de intercambio y el coste de Qt y la recuperación documental. Evitar contar dos veces páginas compartidas.

El [constructor](../qt/third_party/inference-engine/src/gpu_model.cpp#L608) reserva `128 × vocabulario × 4` bytes de logits, 62,50 / 24,56 MiB. El chat requiere una sola fila de 0,488 / 0,192 MiB. Para equipos con poca memoria se propone reservar una fila para `last`, ampliar bajo demanda para `all` y omitir la proyección en `none` como ya hace el motor. Calcular el lote antes de reservar. Adaptar el estimador y probar también perplejidad, filtros y peticiones de múltiples filas. No atribuir al chat las máscaras adicionales que pueda usar el planificador de herramientas.

<a id="ruta"></a>

## 4. Qué ejecuta realmente Julia

El [cliente de Qt](../qt/src/backend.cpp#L141) conversa por líneas JSON con un proceso persistente. [main_ih.cpp](../qt/engine/main_ih.cpp#L139) carga la sesión y deriva peticiones. [generateChat](../qt/engine/ih_session.cpp#L646) combina sistema, documentos, memoria e historial. Tras aplicar la plantilla y tokenizar se calcula el tramo nuevo. [GenerationSession](../qt/third_party/inference-engine/src/generation.cpp#L103) avanza la caché, calcula la última fila, muestrea y emite texto. El punto de entrada a optimizar es `Session → GenerationSession → OpenCLModel::forward`. Cambiar solo el método de generación autónoma del motor dejaría fuera a Julia.

| Parámetro efectivo en GPU | [Julia](../qt/engine/ih_session.cpp#L451) con [argumentos por defecto](../qt/third_party/inference-engine/src/gpu_model.hpp#L27) | [ihengine bench](../qt/third_party/inference-engine/src/cli.cpp#L2737) |
|---|---|---|
| Perfilado por lanzamiento | Activo | Inactivo |
| Multiplicación matriz-vector general | `vec`, `decode_sg=false` | [`sg`](../qt/third_party/inference-engine/src/cli.cpp#L643) con selección por capacidad |
| Sufijo corto de MoE | [`tokenwise_prefill=false`](../qt/third_party/inference-engine/src/generation.hpp#L32) | Hasta 8 tokens, uno por uno si todo el sufijo entra en el límite |
| Caché KV | FP32 aunque [settings.cpp](../qt/engine/settings.cpp#L60) solo valida `f16` en el JSON | FP32 por defecto, seleccionable |
| Otras opciones | Flash activa, escritura KV separada, expertos T4, última fila a CPU | Mismos valores iniciales, con variantes disponibles |

El [valor de lote de Julia](../qt/engine/settings.h#L11) es 256, con tope GPU 128. Si no se especifica backend, `gpuLayers > 0` selecciona OpenCL y cero selecciona CPU. La cifra no reparte capas en esta ruta. `auto` prueba la enumeración y puede fallar después al crear el modelo. Registrar en `ready` dispositivo, plan efectivo, razones de descarte, lote, KV, perfilado y variantes. Rechazar una opción explícita incompatible con un error claro. Con `auto`, liberar por completo la inicialización fallida y probar CPU si su presupuesto lo permite.

### 4.1 Generación de un token

El recuento estático da **259 lanzamientos de kernel por paso** en los dos modelos. Se supone la UHD 620 descrita, una secuencia, un token, pesos residentes, última fila de logits, muestreo en CPU y las fusiones específicas disponibles. Se excluyen depuración y opciones experimentales de entorno.

| Tramo | LFM | OLMoE |
|---|---:|---:|
| Entrada, primera RMSNorm y salida | 3 | 3 |
| Convolución, proyección de entrada y salida | 18 × 3 | 0 |
| Atención por capa, incluidas proyecciones y dos escrituras KV | 6 × 6 | 16 × 9 |
| Suma residual y normalización | 24 × 2 | 16 × 2 |
| FFN densas iniciales | 2 × 4 | 0 |
| Router, top-k, cero, gate/up con activación y down con suma | 22 × 5 | 16 × 5 |

[QKV se fusiona](../qt/third_party/inference-engine/src/gpu_model.cpp#L2439) en ambos modelos. LFM combina normalización y RoPE en un lanzamiento. OLMoE necesita dos normalizaciones globales y dos rotaciones. Las [fusiones de expertos](../qt/third_party/inference-engine/src/gpu_model.cpp#L2832) ya mantienen en GPU los identificadores y los pesos. Confirmar los recuentos con contadores independientes del perfilado. Cambiar variantes, formas o tipos puede cambiar esta tabla.

### 4.2 Lectura del prompt y discontinuidad al pasar de dos a tres tokens

Llamamos `B` a los tokens nuevos de un bloque de una conversación. La [ruta de uno o dos tokens](../qt/third_party/inference-engine/src/gpu_model.cpp#L2726) calcula top-k en dispositivo y procesa los expertos elegidos por token. Con dos crea cuatro subbúferes por token y capa. Para `B ≥ 3`, la [ruta normal agrupada por experto](../qt/third_party/inference-engine/src/gpu_model.cpp#L3100) lee los logits del router en CPU, ordena y reparte en vectores, rellena dos tablas de `E × 128` y las vuelve a escribir. Por experto no vacío crea dos vistas, ejecuta gate, up, activación, down y acumulación, y libera las vistas.

Para `L` capas MoE y `A` expertos distintos utilizados en una capa hay `2 + 5A` lanzamientos por capa, tres transferencias bloqueantes y `2A` subbúferes. Con `B=32` se obtiene el siguiente presupuesto, limitado al tramo MoE.

| Por bloque de 32 | LFM | OLMoE |
|---|---:|---:|
| Transferencias de enrutamiento | 66 | 48 |
| Bytes transferidos, `L × (4BE + 8·128·E)` | 811.008 | 1.179.648 |
| Máximo de subbúferes creados | 1.408 | 2.048 |
| Máximo de kernels MoE | 3.564 | 5.152 |
| Estimación si la selección es uniforme e independiente entre tokens | 3.515 | 5.081 |

Para la última fila, la media de expertos distintos sería `E·(1 − (1 − K/E)^B)`. A ocho tokens da 21 / 42 y a 32 da 31,55 / 63,11. El lenguaje introduce correlación y expertos frecuentes. Medir el histograma real por capa sin guardar texto. La hipótesis es que pesan más las esperas, la preparación de argumentos y la fragmentación del trabajo que el volumen de esas transferencias.

<a id="diseno"></a>

## 5. Diseño propuesto

### 5.1 P0 · Separar ejecución, diagnóstico y selección de variantes

**Causa verificable.** El adaptador pasa cuatro argumentos al constructor. `profiling=true` llega a [OpenCLRuntime::run](../qt/third_party/inference-engine/src/opencl_runtime.cpp#L623), que pide un evento y hace `clWaitForEvents` tras cada lanzamiento. Con el recuento anterior, 64 pasos implicarían 16.576 esperas adicionales al trabajo de prefill. En la rama de éxito copia la traza a `impl_->launches` y no se observa `clReleaseEvent`. La rama de error y la de perfilado inactivo sí liberan el evento. [reset](../qt/third_party/inference-engine/src/gpu_model.cpp#L2098) tampoco vacía esa lista. Hay riesgo de crecimiento sostenido en el proceso persistente. Confirmarlo con un contador de eventos creados y liberados y con medidas de memoria tras calentamiento. La [especificación de OpenCL](https://registry.khronos.org/OpenCL/specs/unified/html/OpenCL_API.html#clReleaseEvent) detalla la liberación de referencias y el orden de los comandos.

1. **Control causal.** Comparar la configuración actual con una sesión idéntica que pase `profiling=false`. Conservar `vec`, T4, FP32 y el mismo troceado. El camino existente agrupa envíos de 16 en 16 y libera eventos, pero aún construye los descriptores de traza y mide el reloj del host.
2. **Ruta normal.** Mantener la [cola en orden](../qt/third_party/inference-engine/src/opencl_runtime.cpp#L129). Reservar el argumento de evento para los comandos que lo necesiten. Evitar cadenas, copias de geometría, lecturas de variables de entorno y preparación de trazas por lanzamiento. Conservar comprobación de errores y contadores baratos. Probar `clFlush` cada 8/16/32/64 lanzamientos y en fronteras de consumo. Distinguir envío de espera.
3. **Diagnóstico.** Usar propiedad automática de los eventos, liberación incluso ante excepciones, muestreo acotado y lectura diferida al finalizar un bloque. Mantener el modo síncrono como depurador. Separar tiempos de cola, ejecución, espera y reloj de la aplicación. Nunca sumar relojes de dominios distintos ni convertir tiempos ausentes en ceros de GPU.
4. **Transferencias.** Las [lecturas y escrituras](../qt/third_party/inference-engine/src/opencl_runtime.cpp#L553) usan `CL_TRUE`. Mantener la barrera cuando la CPU necesita el resultado. Para envíos asíncronos, usar almacenamiento propio hasta completar el evento, incluso para los 4 bytes del token. No reciclar memoria de un bloque cancelado mientras la cola pueda usarla. Drenar o desechar la sesión ante fallo.
5. **Configuración común.** Sustituir en el diseño la lista de booleanos posicionales por opciones con nombre y un plan resuelto compartido por Julia y CLI. Seleccionar por capacidad, tipo, dimensiones, lote, operación y fase. Registrar la decisión real. Una opción de diagnóstico debe poder forzar la ruta anterior sin recompilar.

**Portabilidad.** Comprobar la disponibilidad del kernel compilado, tamaño de subgrupo y límite de grupo por kernel antes de las fusiones. La verificación [inicial de SG8](../qt/third_party/inference-engine/src/gpu_model.cpp#L242) deja fuera guardas en QKV, QK con RoPE, gate/up y down. Varias definiciones están condicionadas por la compilación con subgrupos. `--no-fusion` tampoco controla todas esas ramas. Probar dispositivo sin SG8, SG8 sin SG16 y con ambos. Incluir también el caso sin [soporte de almacenamiento half](../qt/third_party/inference-engine/src/gpu_model.cpp#L301), que afecta a las escalas de pesos cuantizados incluso con KV FP32. Mantener variantes genéricas o descartar el plan antes de ejecutar. [Extensión Intel de tamaño de subgrupo](https://registry.khronos.org/OpenCL/extensions/intel/cl_intel_required_subgroup_size.html).

### 5.2 P1 · Evitar reprocesar la conversación

[La sesión](../qt/engine/ih_session.cpp#L532) compara IDs y conserva los del prompt más los tokens que **ya han pasado por forward**. Un último token emitido puede estar pendiente. En coincidencia exacta se descuenta una entrada para regenerar logits. Reducir el prefijo solo está permitido hoy en CPU para Qwen2. En GPU una divergencia parcial provoca reinicio y en LFM conlleva 18 escrituras de ceros del estado convolucional.

[Qt almacena la respuesta y el razonamiento en campos distintos](../qt/src/main.cpp#L617). El [banco de conversación](../qt/tests/chat_latency.py#L55) reinyecta el texto devuelto completo. Verificar esta diferencia junto con el recorte de espacios, retokenización en fronteras, cambios de memoria o documentos y expulsión de turnos. Contar `prefijo_común`, `prefijo_reutilizado`, `tokens_nuevos` y causa de invalidación. No reintroducir razonamiento oculto para mejorar una métrica.

**Contrato de restauración propuesto**

- Si los IDs procesados son prefijo estricto del nuevo prompt, seguir desde esa posición. Si coinciden todos, conservar la última fila válida asociada a esos IDs o retroceder lo necesario para recalcularla. Los filtros y el muestreo se vuelven a aplicar por petición.
- Para OLMoE con KV contigua y posiciones intactas, truncar lógicamente hasta el prefijo común y sobrescribir el sufijo. Una posición descartada jamás puede entrar en atención.
- Para LFM, guardar en dispositivo el estado de las convoluciones al finalizar el prompt y en límites de turno útiles. Cada punto cuesta `18 × 2 × 2.048 × 4 = 288 KiB`. Conservar al principio dos puntos. Restaurar el más reciente anterior o igual al prefijo común con KV aún válida y reproducir desde ahí. Si no existe, reiniciar. [Exportar el estado completo](../qt/third_party/inference-engine/src/gpu_model.cpp#L1926) transferiría también la capacidad KV.
- Vincular cada punto a conversación, modelo, plantilla, posiciones, versión de KV y secuencia verificada de IDs. Invalidar sucesores tras bifurcación, espacios sobrescritos, cancelación, cambio de modelo o error. Mantener el reinicio inicial obligatorio. Excluir en la primera versión KV paginada o circular. Aislar `plan`, `code` y `title`. Sin persistencia en disco ni reutilización cruzada entre usuarios.

**Criterio.** El estado recuperado debe producir las mismas decisiones que repetir el prompt íntegro con la ruta de referencia. Medir también el coste de capturar puntos en turnos sin reutilización.

### 5.3 P1 · Agrupar el prefill MoE sin viajes por capa a CPU

**Primera etapa, fácil de aislar.** Mantener el router en CPU. Sustituir vectores por experto y tablas rellenas por contadores, sumas prefijas y una lista compacta y estable de `B·K` pares (token, peso). Reutilizar memoria, subir una tabla empaquetada y pasar offsets a los kernels. En B=32 son 22.528 / 32.768 bytes de pares sumando las capas, más índices y la lectura del router. Eliminar [creación y liberación lineal de vistas](../qt/third_party/inference-engine/src/opencl_runtime.cpp#L523). Esta variante proporciona un control para separar el coste de agrupar del de sincronizar.

**Segunda etapa, todo el bloque en dispositivo.** Conservar el cálculo de las rutas y cambiar su representación. [vLLM agrupa asignaciones por experto y tamaño de bloque](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/moe_align_block_size.py). [MegaBlocks](https://arxiv.org/abs/2211.15841) estudia bloques dispersos sin descartar tokens en entrenamiento. Aquí interesa comprobar esa organización en OpenCL Gen9 con pesos GGUF, sin extrapolar sus cifras.

| Paso por capa | Salida y condición de corrección |
|---|---|
| 1. Router y top-k | Producir IDs y pesos por `(token, rango)`. [El kernel actual](../qt/third_party/inference-engine/kernels/gen9/llama_ops.cl#L196) tiene arrays privados de 8 y un paso de 32 en el llamador. La [validación de arquitectura](../qt/third_party/inference-engine/src/architecture.cpp#L312) admite K mayor que ocho. Exigir `1 ≤ K ≤ min(E,8)` antes de invocarlo o usar una ruta segura. Detectar valores no finitos. |
| 2. Contar y compactar | Calcular tamaños por experto, desplazamientos exclusivos y lista estable. Con B ≤ 128 hay a lo sumo 512 / 1.024 asignaciones. Probar un grupo por experto que recorre los IDs frente a histograma y suma prefija en varios kernels. Conservar una correspondencia inversa con cada rango. |
| 3. Construir bloques | Dividir cada lista en grupos de T tokens del mismo experto. Para `n_e` asignaciones, el número real es `Σ ceil(n_e/T)`. Lanzar como máximo `ceil(B·K/T) + E − 1` bloques con máscara para los sobrantes. Evitar leer la cuenta en CPU o esperar entre grupos dentro de un kernel. |
| 4. Gate y up | Por bloque y fila, decodificar los pesos Q4_K una vez para hasta T entradas. Fusionar SiLU y producto si compensa la presión de registros. Mantener como alternativa las dos proyecciones separadas. Guardar `act[B·K,F]`. |
| 5. Down | Elegir Q4_K o Q6_K por capa. Escribir `parcial[B·K,D]` sin solapar destinos. No emitir sumas concurrentes sobre la salida de un token. |
| 6. Reducción | Un propietario por `(token, dimensión)` aplica cada peso exactamente una vez. Sumar en orden de experto ascendente como el prefill actual. En generación conservar el orden de rango de la ruta original. |

Objetivo estructural de **6–9 lanzamientos por capa MoE**, sin lecturas del router por CPU ni subbúferes temporales. Las barreras entre fases corresponden a kernels de la misma cola. En B=128, `act` en FP32 requiere 3,5 / 4 MiB y `parcial` 4 / 8 MiB. Los temporales actuales dimensionados para B son insuficientes para `B·K`. Compartirlos entre capas, verificar desbordamientos de tamaños y offsets, actualizar el presupuesto y enmascarar solo el relleno. Si el coste de lanzar grupos vacíos domina, comparar una cuadrícula persistente acotada con índice de bloque atómico, sin espera global.

**Cuándo agrupar.** Medir el sufijo completo y también la cola de un prompt largo. Comparar un token por llamada, dos juntos, agrupación CPU compacta y agrupación GPU para 1, 2, 3, 4, 8, 9, 16, 21, 32, 64 y 128. En los bloques intermedios conservar `LogitRows::none`. No fijar el corte de ocho tokens del banco para ambos modelos sin medir.

**Cuándo reutilizar más pesos.** Con selección uniforme, `n_e` sigue una binomial de parámetros B y 1/8. A B=32, T4 da unos 43,87 / 87,75 bloques por capa y T8 unos 32,00 / 64,01. El recorrido ideal de expertos por token bajaría de 190,5 a 139,0 MiB en LFM y de 159,4 a 116,3 MiB en OLMoE. A B=8 la diferencia es mínima. [Los ensayos T4/T8 del motor](../qt/third_party/inference-engine/docs/SDD_OPTIMIZACION_DECODE_GEN9.md#L626) ya observaron pérdida de paralelismo con T8. Partir de T4 y probar T8 solo con ocupación suficiente. Distinguir este ajuste de los bloques de ocho de las proyecciones densas.

### 5.4 P1 · Reducir los milisegundos por token

Aplicar cada variante por separado sobre la referencia P0. Medir tanto kernels aislados como generación continua. Mantener el formato de los bloques y acumulación FP32.

| Operación | Prueba propuesta | Razón y límite |
|---|---|---|
| Proyección de salida y proyecciones densas | Comparar `vec`, SG8 y SG16 solo en Q6_K cuando se pueda fijar ese tamaño. Usar SG8 para Q4_K. Probar por separado la salida y las 36 proyecciones de convolución de LFM. | [run_matmul](../qt/third_party/inference-engine/src/gpu_model.cpp#L1142) ya copia la última fila cuando hace falta. [Los resultados anteriores de SG16](../qt/third_party/inference-engine/README.md#L715) son favorables en algunos densos Q6_K y desfavorables en Q4_K. El selector general no modifica por sí solo los expertos fusionados. |
| Inicialización de salida | Suprimir `zero_f32` solo en rutas con escritura completa. Ensayar con memoria previamente envenenada y verificar cada posición. | [down_sum](../qt/third_party/inference-engine/kernels/gen9/llama_ops.cl#L5028) y [weighted_sum](../qt/third_party/inference-engine/kernels/gen9/llama_ops.cl#L162) asignan cada elemento. Ahorro estructural de 22 / 16 lanzamientos. `scatter_weighted` acumula con `+=` y necesita inicialización. |
| Down de expertos | Comparar el SG8 actual, que recorre K en serie por fila, con un subgrupo por experto dentro del mismo grupo de fila. Guardar K sumas locales y reducir en orden fijo. Ensayar dos filas por grupo y variantes para 7 / 4 bloques de 256. | K=4 y K=8 producen grupos de 32 y 64. La barrera adicional y la presión de registros pueden superar la ganancia. Registrar ocupación, uso de memoria privada y tiempo en Q4_K y Q6_K. |
| Gate/up y router | Mantener [gate/up fusionado](../qt/third_party/inference-engine/kernels/gen9/llama_ops.cl#L2985). Probar dos filas para reutilizar la activación. En top-k, comparar el único elemento de trabajo actual con un grupo por token y reducción estable. | El router es pequeño. Solo fusionar proyección y selección si el tiempo de lanzamiento domina y caben todas las dependencias en un grupo. No introducir barreras globales. |
| K y V | Probar `--fuse-kv` en FP32 y FP16 por separado. | Evita 6 / 16 lanzamientos. [La medición previa](../qt/third_party/inference-engine/README.md#L658) da +0,8 % en generación y −1,4 % en lectura. |
| Elección del token | Comparar lectura de logits de 512.000 / 201.216 bytes y argmax CPU con [dos kernels de selección](../qt/third_party/inference-engine/src/gpu_model.cpp#L3477) que devuelven 4 bytes. | Sigue siendo necesaria la proyección completa. El ensayo previo de `--gpu-greedy` dio −1,7 %. En LFM hay que repetir por su vocabulario. |

La selección GPU será **por petición**, exclusivamente con temperatura cero, sin transformación del historial, penalizaciones, sesgos, filtros de gramática o JSON, petición de logits, top-k de salida ni logprobs. Conservar empates, parada, semilla y tratamiento UTF-8. [El generador](../qt/third_party/inference-engine/src/generation.cpp#L183) omite el filtrado si se usa la selección GPU y [el muestreador](../qt/third_party/inference-engine/src/sampler.cpp#L140) puede transformar logits incluso a temperatura cero. Evitar que una decisión global de chat cambie el planificador.

Dejar **ausente** `IH_ENABLE_FUSED_SHORTCONV`. [La guarda](../qt/third_party/inference-engine/src/gpu_model.cpp#L2386) se activa por presencia, incluso con `0`, y documenta tokens de relleno en LFM compacto. Exigir primero paridad de activaciones y estado al cruzar bloques, reiniciar y alternar conversaciones.

### 5.5 P2 · Atención a medida que crece el contexto

[La selección actual](../qt/third_party/inference-engine/src/gpu_model.cpp#L1519) ya usa atención fusionada hasta 128 posiciones y Flash después, para estas dimensiones. En [attention_flash_f32](../qt/third_party/inference-engine/kernels/gen9/llama_ops.cl#L6396) cada grupo procesa una consulta y una cabeza. Recorre secuencialmente las posiciones y realiza 9 / 10 barreras locales por posición para dimensión 64 / 128. En generación OLMoE ofrece solo 16 grupos para 24 unidades de cómputo. La oportunidad está en paralelizar también la secuencia.

1. Comparar primero KV FP16 con acumulación FP32 frente a FP32, especialmente en OLMoE a 2.048 y 4.096. FP16 reduce a la mitad la memoria para el mismo contexto. Determinar por medición si las conversiones compensan. Reservar Q8_0 para presión de memoria y medir degradación de calidad por separado. [kv_write_quant](../qt/third_party/inference-engine/kernels/gen9/llama_ops.cl#L6192) recalcula extremos del bloque por elemento. Probar una reducción cooperativa por 32 valores y una sola escritura de escala. Dejar Q4_0 fuera del perfil inicial.
2. Probar particiones de 64, 128 y 256 posiciones para una consulta, siguiendo el principio de [Flash-Decoding](https://pytorch.org/blog/flash-decoding/). Cada partición produce máximo `m_i`, suma `z_i = Σ exp(score − m_i)` y vector `u_i = Σ exp(score − m_i)·V`. Un segundo kernel calcula `m = max(m_i)` y `Σ exp(m_i − m)·u_i / Σ exp(m_i − m)·z_i`. Omitir segmentos vacíos, garantizar al menos una clave válida y conservar causalidad. En OLMoE a 2.048 con particiones de 128 se pasa de 16 a 256 grupos y unos 130 KiB de parciales FP32 reutilizables por capa.
3. En LFM evaluar compartir una carga KV entre dos o cuatro cabezas Q del mismo grupo, combinándolo con particiones solo si mejora la ocupación. Comparar reducciones de subgrupo con las barreras locales. Conservar la vía actual en longitudes cortas y para formatos o disposiciones sin validación.

### 5.6 P2–P3 · Carga, CPU y métodos que requieren evidencia adicional

**Arranque.** Separar apertura, compilación, subida, primer uso real y respuesta caliente. [OpenCLRuntime::build](../qt/third_party/inference-engine/src/opencl_runtime.cpp#L421) calcula una clave y compila desde fuente. Si el coste persiste tras la caché del controlador, evaluar binario local con campos de longitud explícita para fuente, opciones, dispositivo, capacidades y versión del controlador. Validar al cargar y recompilar si se rechaza. No mezclar esta ganancia con generación caliente.

**Memoria unificada.** Comparar la [copia actual y la variante de puntero de host](../qt/third_party/inference-engine/src/gpu_model.cpp#L789). [Intel recomienda](https://www.intel.com/content/www/us/en/developer/articles/training/getting-the-most-from-opencl-12-how-to-increase-performance-by-minimizing-buffer-copies-on-intel-processor-graphics.html) direcciones alineadas a 4.096 y longitudes múltiplo de 64 para evitar copias en ese escenario. La [vista GGUF](../qt/third_party/inference-engine/src/gguf.cpp#L673) suma el desplazamiento al mapeo. En LFM el inicio de datos está a 8.238.560 bytes, resto 96 al dividir por 128. Todos los tamaños de tensor son múltiplos de 128 y el tamaño total cuadra sin huecos. Con esta distribución, los punteros directos no cumplen la alineación recomendada de página. OLMoE comienza a 1.781.760 bytes, alineado a página, y hay que verificar cada offset. Medir copias internas, fallos de página y pico físico. Mantener el propietario del mapeo hasta liberar los búferes y evitar descartar páginas en uso.

**CPU e híbrido.** Comparar primero [CPU cuantizada AVX2 con activaciones Q8_K](../qt/third_party/inference-engine/src/weights.cpp#L693) con 1, 2, 4 y 8 hilos. Si gana en la mezcla real, ofrecerla en `auto` con una decisión explicable y estable por sesión. La CPU y la UHD compiten por DRAM y presupuesto térmico. Sumar sus velocidades aisladas sobrestimaría el potencial del reparto.

- El [reparto por capas](../qt/third_party/inference-engine/src/hybrid_model.cpp#L17) transfiere una activación de 8 KiB por token en el corte. Antes de medirlo, verificar el último residual. `prefix_only` [omite la norma de salida](../qt/third_party/inference-engine/src/gpu_model.cpp#L335), pero [la última capa](../qt/third_party/inference-engine/src/gpu_model.cpp#L3405) puede usar ese búfer como `next_norm` antes de devolver el estado oculto. Es un riesgo estático por reproducir.
- La [carga híbrida de expertos](../qt/third_party/inference-engine/src/gpu_model.cpp#L963) prepara también las vistas CPU tras cargar la GPU y presupone expertos en todas las capas, incompatible en principio con las dos densas de LFM. En chat B=1 la rama de [slots](../qt/third_party/inference-engine/src/gpu_model.cpp#L2727) precede a la rama que alcanza [el reparto híbrido](../qt/third_party/inference-engine/src/gpu_model.cpp#L3047). No atribuir un resultado a `IH_HET_MOE` ni a su volcado de rutas sin un contador de uso. [La carga dinámica por capas](../qt/third_party/inference-engine/src/gpu_model.cpp#L224) hoy excluye MoE.
- Si falta capacidad, estudiar expertos residentes por dispositivo y transferir activaciones en vez de matrices. [Fiddler](https://arxiv.org/abs/2402.07033) y [el trabajo sobre descarga de MoE](https://arxiv.org/abs/2312.17238) motivan esta comparación. Medir reutilización por capa, fallos de caché, solapamiento real y coste de predicciones fallidas. Una predicción de experto solo puede anticipar su disponibilidad. La selección final pertenece al router.

**Generación especulativa.** Tras abaratar la verificación de bloques y la restauración, ensayar uno o dos candidatos por coincidencia de secuencias del prompt. Proyectar todas las filas necesarias, verificar con el modelo objetivo, restaurar KV y convoluciones tras el primer rechazo y emitir solo tokens confirmados. Empezar por greedy exacto. Para muestreo se requiere [aceptación y corrección de la distribución](https://proceedings.mlr.press/v202/leviathan23a.html). Exigir `tiempo_propuesta + verificación + restauración < media_tokens_confirmados × tiempo_normal_por_token`, incluida la salida al vocabulario. [LiquidAI ofrece DSpark para este LFM](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-DSpark) con 327,7M de parámetros BF16. El forward DSpark ya está integrado en CPU y verificado con el objetivo 8B: el texto coincide, pero no acelera porque el A1B decodifica barato y el draft en CPU más la verificación cuestan más que los tokens ahorrados. Falta ejecutar el draft en OpenCL y repetir la medida con el objetivo en GPU antes de descartarlo.

**Otras alternativas.** Tratar Q3_K y Q2_K como modelos con validación de calidad propia. Menos bytes pueden implicar más instrucciones y perder fusiones. Mantener aparte el rendimiento multiusuario. [El ensayo de OLMoE con ocho secuencias](../qt/third_party/inference-engine/README.md#L235) pasó de 11,4 a 22,7 tok/s agregados. Esperar para completar un lote puede empeorar la primera respuesta individual.

<a id="validacion"></a>

## 6. Protocolo de validación futura

### 6.1 Medir lo que percibe la persona

Usar reloj monotónico y un identificador de petición. Dentro de cada proceso calcular diferencias de tiempo. Correlacionar por identificador sin restar marcas de dominios distintos. Publicar p50 y p95 por escenario, por modelo y con intervalos de confianza. Mantener por separado los tiempos siguientes.

| Métrica | Puntos de medida |
|---|---|
| Arranque | Creación del proceso a `ready`, con carga, compilación y subida desglosadas. Distinguir proceso nuevo de caché de archivos fría. |
| Primer token del modelo (TTFT) | Recepción de la petición a primer ID muestreado. Desglosar cola, recuperación documental, plantilla, tokenización, restauración, prefill y selección. |
| Primer fragmento del protocolo | Escritura de solicitud a primer `delta`. [La sesión](../qt/engine/ih_session.cpp#L577) puede emitir una marca sintética si la plantilla termina con `<think>`. Identificarla aparte. |
| **Primera respuesta visible** | Pulsación de Enviar al primer repintado con texto de respuesta válido tras [separar el razonamiento](../qt/src/main.cpp#L211). Medir también tokens de razonamiento previos. Una respuesta vacía, solo etiquetas o ilegible cuenta como fallo. |
| Prefill | Tokens realmente evaluados divididos por tiempo de prefill. Publicar también tokens totales, reutilizados y reevaluados, y los ms totales. |
| Generación | ms por `decode_forward_end`, distribución entre IDs y entre actualizaciones visibles, tiempo total y tokens emitidos. Publicar la tasa sobre pasos efectivos. |
| Recursos | Picos de RSS/PSS, asignaciones OpenCL, memoria disponible, intercambio, fallos de página, carga, frecuencia y temperatura. Eventos pendientes, esperas, descargas, escrituras, bytes, subbúferes y kernels por etapa. |

El [banco de CLI](../qt/third_party/inference-engine/src/cli.cpp#L3054) calcula `tg / (total − prefill)`. El primer token sale de los logits del prompt. Con 65 tokens y sin parada anticipada hay [64 pasos adicionales](../qt/third_party/inference-engine/src/generation.cpp#L268). Con TG4 el cociente 4/3 ya distorsiona una comparación de pasos. Guardar los pasos individuales y el tiempo de muestreo. No imputar una tasa de generación a respuestas directas de memoria ni mezclar métricas de servidor con una conversación.

### 6.2 Pruebas que se pueden repetir

Los comandos siguientes ilustran los controles disponibles. **No se han ejecutado.** Usar la raíz de Julia, `IH` para el ejecutable `ihengine`, `ENGINE` para `julia-inference-engine`, `M` para cada GGUF verificado y `P` para un archivo UTF-8 fijo con más de 128 tokens. Registrar compilación Release, hash de binarios y variables `IH_*` y `JULIA_*` de rendimiento, sin volcar datos personales ni credenciales.

```bash
"$IH" bench --model "$M" --backend opencl_gen9 --device UHD \
  --prompt-file "$P" --context 2048 --pp 32 --tg 65 --repeat 5 \
  --decode-variant vec --kv-type f32 --json

"$IH" bench --model "$M" --backend opencl_gen9 --device UHD \
  --prompt-file "$P" --context 2048 --pp 32 --tg 65 --repeat 5 \
  --decode-variant sg --kv-type f32 --json

IH_CPU_THREADS=4 "$IH" bench --model "$M" --backend cpu --cpu-quantized \
  --prompt-file "$P" --context 2048 --pp 32 --tg 65 --repeat 5 \
  --kv-type f32 --json

JULIA_INFERENCE_DEVICE=UHD python3 qt/tests/chat_latency.py \
  "$ENGINE" "$M" --backend opencl_gen9 --sessions 5
```

`bench` [limita prefill GPU a 128](../qt/third_party/inference-engine/src/cli.cpp#L2668) y puede repetir el cuerpo del prompt para alcanzar la longitud. Verificar `pp_token_sha256` y backend efectivo. `--context 2048` reserva capacidad, por sí solo no mide atención sobre 2.048 posiciones. [chat_latency.py](../qt/tests/chat_latency.py#L15) fija contexto 512, salida 16, inicia tras `ready` y omite el dibujo de Qt. Sirve de control del protocolo. La medición de interfaz, el cambio aislado de perfilado en Julia y la instrumentación detallada requieren trabajo posterior.

| Grupo | Casos mínimos | Qué resuelve |
|---|---|---|
| A · Integración | Julia actual, solo perfilado apagado, ruta sin eventos, luego SG. FP32 y T4 fijos. Comparar CPU cuantizada y opcionalmente llama.cpp con los mismos IDs. | Atribuir la diferencia inicial y fijar una referencia limpia para lo demás. |
| B · Router | Sufijos de la sección 5.3 y entradas de 127/128/129, 130, 131, 136 y 257. T1, T4 y T8 con rutas normales, uniformes y concentradas. | Encontrar el cruce entre métodos y detectar colas pequeñas mal resueltas. |
| C · Generación | Aislar salida, SG8/16, cero, down, argmax GPU y escritura KV. Probar 65 y 129 tokens de salida en pruebas de motor. | Atribuir ms por paso y detectar cambios del primer token. |
| D · Contexto | Alcanzar realmente 127, 128, 129, 512, 1.024 y 2.048 posiciones, después cerca de 4.096 y de 8.192 solo en LFM. Dejar margen para la salida. FP32, FP16 y Q8_0 por separado. | Medir el cambio de kernel y el cruce entre pesos y atención. |
| E · Conversación | Inicio, continuación, coincidencia exacta, editar un turno, añadir un dato, cambiar documento, razonamiento, herramienta, cancelación, cambio de modelo y vuelta. | Comparar caché y repetición íntegra del prompt con Qt real. |
| F · Resistencia | Sesión prolongada, cambios de modelo, falta de memoria, compilación fallida, dispositivo sin subgrupos y equipo de 8 GB. | Descartar degradación térmica, crecimiento de eventos y contaminación de estado. |

Hacer cinco repeticiones exploratorias y confirmar solo las variantes prometedoras. Para adoptarlas, alternar A/B y B/A en al menos 30 pares por escenario objetivo y ampliar a 100 observaciones independientes por variante cuando decida el p95. Agrupar por sesión en el remuestreo estadístico. Mismo modo de alimentación, afinidad, datos de entrada y carga de escritorio controlada. Registrar calentamiento y repetir ventanas sostenidas de cinco minutos. Conservar ejecuciones fallidas y motivo. No elegir una variante con datos térmicamente incomparables o resultado incierto.

### 6.3 Corrección antes de rendimiento

1. **Entrada.** Verificar hashes completos, apertura, plantilla y secuencia de IDs contra el tokenizador de referencia en un turno y varios. LFM emplea `lfm2` con BOS 124894 y EOS 124900. OLMoE usa `olmo` con ambos en 50279. La plantilla 0125 menciona `eos_token`, mientras [el entorno Jinja local](../qt/third_party/inference-engine/src/chat_template.cpp#L1201) proporciona `bos_token` y puede derivar al [formato por familia](../qt/third_party/inference-engine/src/chat.cpp#L66). Comprobar explícitamente separadores de asistente y EOS en historial. Confirmar que no cambia la plantilla de LFM para razonamiento y herramientas.
2. **Operadores y rutas.** Probar empates, sesgo que cambia el ganador, logits extremos, expertos vacíos, todos los tokens en los mismos K expertos y K fuera del límite. Exigir cobertura exacta de `B·K` pares sin duplicados. Ampliar la [comprobación de cobertura](../qt/third_party/inference-engine/src/scheduler/planner.cpp#L76) a pesos, orden y salidas. En el mismo vector de entrada exigir IDs idénticos y error absoluto de pesos ≤ 10⁻⁶ frente a referencia FP32. Inspeccionar cualquier diferencia en la frontera K/K+1.
3. **Estado.** Comparar cada bloque con el cálculo completo, especialmente antes y después de convoluciones y capas de atención. Validar todas las formas de logits, inicio distinto de cero, restauración, reinicio, memoria envenenada y cancelación. Con cambios exclusivamente de cola, vistas u omisión del cero exigir identidad bit a bit en el mismo controlador. Con otro orden aritmético medir error absoluto, relativo, divergencia KL, margen de top-1 y primer punto de divergencia sobre la misma secuencia forzada.
4. **Calidad.** Exigir coincidencia greedy en la batería determinista de regresión para activar una optimización exacta. Para cambios de precisión, comparar por separado sobre al menos 10.000 tokens puntuados de texto español, código, documentación y diálogo, separando ajuste de evaluación. Propuesta inicial de máximo +1 % relativo de perplejidad, acuerdo top-1 ≥ 99 % sobre secuencias forzadas y cero regresiones en pruebas funcionales críticas. Revisar resultados por tarea. La [perplejidad histórica cambia de signo relativo al ampliar la muestra](../qt/third_party/inference-engine/docs/SDD_OPTIMIZACION_DECODE_GEN9.md#L652).
5. **Producto.** Incluir respuestas que deben cumplir una instrucción concreta, cita de un dato del historial, texto multibyte, JSON válido y límites de herramientas. Conservar una prueba densa de LFM2.5-230M y otra de Qwen. [La prueba de MoE](../qt/third_party/inference-engine/tests/test_main.cpp#L3213) puede omitirse sin los GGUF externos y [la de LFM MoE](../qt/third_party/inference-engine/tests/test_main.cpp#L3337) usa metadatos de 24B. [La prueba Qt con modelo real](../qt/tests/real_model_test.cpp#L13) también es opcional. En la campaña específica, un `SKIP` de un modelo objetivo deja la validación pendiente.

<a id="entrega"></a>

## 7. Decisiones de adopción y reversión

Estos umbrales de trabajo son propuestas para decidir si merece la pena mantener cada cambio. No constituyen predicciones de rendimiento.

| Orden futuro | Condición de salida | Si no se cumple |
|---|---|---|
| 0. Fijar referencia reproducible | Identificar fuentes locales, binarios, controlador y GGUF. Ambos modelos abren y pasan entrada y generación de referencia. | Aislar compatibilidad y publicar qué escenarios quedan sin validar. |
| 1. Integración y cola | Cero esperas de host por kernel en modo normal, eventos y trazas acotados, sin crecimiento acumulativo entre turnos. Medir la diferencia en Julia. | Conservar el diagnóstico acotado y aislar la espera real con contadores. |
| 2. Prefijo y prefill | Objetivo de al menos 15 % menos tiempo mediano al primer texto visible en el escenario afectado. Separar continuación de primer turno. | Mantener solo las mejoras verificadas y la ruta anterior para tamaños no favorecidos. |
| 3. Generación y atención | Objetivo de al menos 8 % menos ms por paso en una sesión sostenida o 10 % en el tramo largo al que se dirige la variante. | Conservar la combinación previa por dispositivo, modelo y longitud. |
| 4. Memoria y rutas opcionales | Ahorro físico verificable que permita el escenario ajustado sin intercambio sostenido ni degradación de calidad. Para híbrido y especulación exigir ventaja frente a la mejor ruta simple. | Desactivar la variante y documentar el coste observado. |

Para cambios de velocidad exigir un intervalo de confianza del 95 % del cociente de tiempos emparejados (candidato / referencia) por debajo de 1 y vigilar que el p95 de primera respuesta y la mediana de la otra fase no empeoren más del 5 %. Repetir si el margen de incertidumbre impide decidir. Un arreglo de recursos o corrección se evalúa por su propia condición, incluso si su efecto en tok/s es neutro.

Cada cambio debe poder desactivarse individualmente. Guardar en el futuro un manifiesto de configuración efectiva y resultados por petición, sin conversaciones privadas. Si una variante falla durante un turno, descartar estado incompleto y restaurar únicamente un prefijo verificado. Tras haber emitido texto, evitar reintentos que dupliquen salida. Versionar el plan por GPU, controlador, fuentes de kernel, GGUF, forma y precisión. Volver a los valores seguros al cambiar cualquiera de ellos.

**Primera decisión de ingeniería.** Medir la misma compilación instrumentada de Julia con y sin perfilado, manteniendo idénticas las demás opciones. Comparar a continuación con la CPU cuantizada y con la configuración de subgrupos del banco. Este orden permite decidir cuánto del presupuesto restante corresponde al prefill, a la salida de LFM o a la atención de OLMoE antes de invertir en nuevos kernels.
