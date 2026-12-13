# SDD de Julia

## 1. Decisión de producto

Julia es una compañera local que conversa, recuerda lo que se le cuenta y puede
actuar sobre el proyecto elegido. El objetivo de esta versión no es competir por
parámetros: es conseguir que **la primera palabra aparezca rápido en un portátil
sin GPU** y que la conversación se sienta continua.

La decisión principal es usar **inference-engine como motor obligatorio de
Julia**. No es una dependencia opcional ni un experimento paralelo: CMake falla
si se intenta compilar Julia sin él. `llama.cpp` se conserva únicamente como
motor de compatibilidad para modelos y configuraciones antiguas; las funciones
nuevas — streaming, memoria de conversación, enrutado rápido y métricas— se
diseñan y prueban primero en inference-engine.

El perfil de referencia para hardware limitado es **LFM2.5-230M Q4_K_M**. La sección 3 recoge una ejecución exploratoria y la sección 9 mide la variabilidad entre procesos. La memoria directa, la generación libre y la carga del GGUF tienen costes diferentes y se evalúan por separado.
Para quien priorice calidad sobre latencia, el perfil de calidad es
**Qwen2.5-1.5B-Instruct Q4_K_M**; el perfil intermedio es
**Qwen2.5-0.5B-Instruct Q4_K_M**. La optimización concreta de esta versión se
centra en el perfil LFM2, sin romper la ruta Qwen2.

| Decisión | Resultado |
|---|---|
| Motor | inference-engine integrado y obligatorio |
| Perfil rápido | LFM2.5-230M Q4_K_M, 146 MiB |
| Perfil equilibrado | Qwen2.5-0.5B-Instruct Q4_K_M, 469 MiB |
| Perfil de calidad | Qwen2.5-1.5B-Instruct Q4_K_M, 1,04 GiB |
| Memoria | historial Qt + tarjeta de memoria + exportación/restauración MV2 |
| Agente | enrutador determinista para órdenes claras; planificador JSON para el resto |
| Interfaz | Qt 6 Widgets, streaming visible y avatar de Julia en cada respuesta |

## 2. Objetivos y restricciones

### 2.1 Objetivos medibles

1. **Latencia percibida.** En el perfil rápido, envío → primer fragmento visible
   por debajo de 1 s en el portátil de referencia.
2. **Continuidad.** El segundo turno debe reutilizar la caché y mostrar su primer
   token por debajo de 0,8 s en el perfil rápido.
3. **Arranque.** El evento `ready` debe llegar por debajo de 0,5 s con el modelo
   en caché de sistema de archivos.
4. **Memoria.** Julia debe recordar nombres, mascotas, viajes y preferencias
   dentro de la conversación, y recuperar conversaciones MV2 confirmadas.
5. **Agente.** Las órdenes explícitas de listar, leer y crear archivos deben
   resolverse sin esperar a un planificador generativo.
6. **Privacidad.** Ninguna conversación, ruta o memoria sale del equipo.
7. **Accesibilidad.** Toda acción debe tener nombre accesible, texto alternativo
   o una alternativa de teclado.

### 2.2 Restricciones de referencia

- CPU x86-64 de cuatro núcleos, 8 GB de RAM, sin GPU dedicada.
- Modelos GGUF locales; no se empaquetan pesos en el `.deb`.
- Qt 6.4 o posterior, CMake, C++17, Zstandard e ICU.
- El motor se comunica por `QProcess` y JSON Lines; la interfaz nunca se bloquea
  esperando una generación.
- La ventana debe seguir respondiendo al teclado, al desplazamiento y al botón
  **Detener** mientras el motor calcula.

## 3. Modelo recomendado y evidencia

### 3.1 Comparación realizada

Medición de cuatro turnos en un mismo proceso, CPU, greedy, contexto 512, máximo
16 tokens de salida, cuatro hilos y aislamiento en cuatro núcleos. El primer turno
introduce un dato; el segundo pide una frase con la tarjeta ya presente; el
tercero repite la petición y ejercita la caché KV; el cuarto pregunta el nombre y
ejercita la memoria determinista. El cronómetro empieza después de `ready`.

| Modelo | Turno 1 (TTFT / total) | Turno 2 generativo | Turno 3 con caché | Turno 4 memoria | Carga |
|---|---:|---:|---:|---:|---:|
| **LFM2.5-230M Q4_K_M** | **1,12 s / 1,22 s** | **0,37 s / 0,64 s** | **0,39 s / 0,65 s** | **0,00 s** | **0,08 s** |
| Qwen2.5-0.5B Q4_K_M | 4,91 s / 6,04 s | 1,43 s / 5,44 s | 2,02 s / 6,16 s | 0,00 s | 0,20 s |
| Qwen2.5-1.5B Q4_K_M | 11,36 s / 12,03 s | 3,06 s / 4,96 s | 4,01 s / 6,34 s | 0,00 s | 0,21 s |

La tabla es una observación de ingeniería, no una clasificación universal. Las
cifras varían con la carga del sistema, la versión del compilador y el estado de
la caché de archivos. En una observación descargada, LFM2.5-230M llegó a 0,76 s
en el primer turno. El segundo turno reutilizó 101 tokens y el tercero 131. El
banco de prueba conserva la salida textual para detectar respuestas rápidas pero
incorrectas.

La ejecución completa está en
[latencia-2026-12-09.jsonl](evidencias/latencia-2026-12-09.jsonl) y su resumen en
[latencia-2026-12-09-resumen.json](evidencias/latencia-2026-12-09-resumen.json).

SmolLM2-135M respondió rápido pero repitió la instrucción; Gemma 3 270M contestó
«Entendido» también a la pregunta por el gato. Qwen2.5-0.5B fue más rápido que
Qwen1.5B, pero en la frase libre confundió gato con perro. Qwen1.5B mantuvo la
coherencia a costa de un prefill de casi diez segundos. Por eso el perfil rápido
es LFM2.5-230M y el perfil de calidad es Qwen1.5B.

### 3.2 Por qué LFM2.5-230M

- Es el único candidato que cumple el presupuesto de interactividad en CPU.
- Su familia `lfm2` está soportada por inference-engine y su plantilla de chat se
  detecta automáticamente.
- El modelo cabe en memoria y deja espacio para la caché KV, el índice y Qt.
- Acierta el dato de memoria en el caso de dos turnos, aunque con más historia
  tiende a divagar; por eso la interfaz añade una tarjeta de memoria compacta y
  el agente usa un enrutador determinista para las órdenes claras.

Licencia: LFM Open License 1.0 (`other` en el catálogo). Los pesos no se
redistribuyen con Julia; antes de anunciar compatibilidad comercial hay que
revisar la licencia completa. El catálogo incluye el SHA-256
`7bbd90384d3deffe4c646ec9643b212802d32d4ce417c90a1ec9282100650062`.

### 3.3 Perfiles

| Perfil | Modelo | Cuándo usarlo | Presupuesto |
|---|---|---|---|
| Rápido | LFM2.5-230M Q4_K_M | Uso interactivo, equipos de 4 GB | TTFT < 1 s |
| Equilibrado | Qwen2.5-0.5B Q4_K_M | Más calidad y herramientas, equipo de 8 GB | TTFT < 3 s |
| Calidad | Qwen2.5-1.5B Q4_K_M | Respuestas largas y matices, sin prisa | TTFT < 8 s |

El modelo se elige en **Motor → Modelos**. El catálogo incluye el perfil rápido
con URL, tamaño y hash; la descarga se verifica antes de activarla.

### 3.4 OpenCL verificado en Gen9

La compilación del paquete enlaza `libOpenCL` y el motor elige la GPU Intel UHD
620 (OpenCL 3.0 NEO, driver 24.35.030872) con
`JULIA_INFERENCE_BACKEND=opencl_gen9` o `auto`. En esa máquina, LFM2.5-230M
entregó el primer fragmento en **0,80 s / 0,34 s / 0,35 s** en los turnos generativos. En los turnos 2 y 3 respondió «Entendido.» cuando se le pidió una frase sobre el gato. El turno 4 recuperó el nombre correcto mediante la ruta directa. Qwen2.5-0.5B también funciona en OpenCL, pero su prefill es más lento
que en CPU en esta GPU integrada; para ese modelo se recomienda CPU. La
restauración de instantáneas de turno también se validó en la UHD 620: la misma
respuesta que una sesión limpia y 101 tokens reutilizados.

La ruta OpenCL usa por defecto **perfilado desactivado** y **decode por
subgrupos (`sg`)**, igual que el banco de promoción. En la serie de veinte
sesiones, el primer fragmento del turno 2 bajó de 0,403 s a 0,110 s y la
generación por token de 0,191 s a 0,082 s. El perfilado se reactiva con
`JULIA_OPENCL_PROFILING=1`; `JULIA_OPENCL_DECODE_VARIANT=vec|scalar` conserva
las rutas de control. Si el dispositivo no anuncia subgrupos, el motor cae a
`vec` o `scalar`.

También se midió el MoE **LFM2.5-8B-A1B Q4_K_M** en la misma GPU con contexto
512 y 16 tokens de salida: carga en caliente 2,7 s, prefill de 3,5 s para 80
tokens y 2,0 s para 16 tokens. La ruta genérica con reutilización T4 fue la
mejor; los kernels Intel de expertos fueron unas tres veces más lentos
(11,3 s de prefill), T8 no mejoró, T1 empeoró y los lotes 64/32 tampoco. KV f16
quedó empatado en prefill. El prefill MoE agrupado reduce los lanzamientos de
2.832 a 1.111 y, en tres pares alternos, baja el prefill de 4,17 s a 3,27 s
(−22 %) manteniendo el mismo texto con 16 y 64 tokens. La misma ruta se validó
con OLMoE-1B-7B-0125 (64 expertos, 8 activos): prefill 2,75 s frente a 3,55 s
(−23 %) y el mismo texto.

La atención flash f32 usa reducción por subgrupos de 32 lanes. En un prompt de
6.000 bytes con contexto 2.048, el tiempo de atención bajó de 7,57 s a 3,45 s
(−54 %) y el total de dispositivo de 13,86 s a 10,49 s (−24 %). La misma
reducción se aplicó a KV f16: el prefill largo bajó de ~13,2 s a ~9,3 s. Con
SG32, f16 queda ~2 % por delante de f32 en prefill largo y ahorra memoria, pero
sigue siendo algo más lento en contexto 512; f32 permanece por defecto. La
atención SG32 también cubre KV cuantizada (q8_0/q4_0): ambas rutas funcionan y
generan el mismo texto, pero son más lentas en la UHD 620 (~10,0-10,9 s de
prefill largo) y quedan opt-in para presión de memoria. La ruta anterior se
conserva para dispositivos sin subgrupos de 32.

La primera petición debe reiniciar el estado recurrente: los buffers OpenCL se
crean vacíos y el estado shortconv de LFM2 no puede leerse con basura. El motor
ahora ejecuta `reset()` cuando la caché está vacía. El kernel fusionado de
shortconv Q4_K queda opt-in (`IH_ENABLE_FUSED_SHORTCONV`) hasta disponer de una
prueba de regresión contra la ruta genérica; la ruta genérica es la que se usa y
produce respuestas válidas. La evidencia está en
[latencia OpenCL](evidencias/latencia-opencl-2026-12-09.jsonl).

## 4. Arquitectura

```text
┌──────────────────────────────┐
│ julia (Qt 6 Widgets)         │
│ ventana, historial, memoria  │
└──────────────┬───────────────┘
               │ JSON Lines por stdin/stdout
┌──────────────▼───────────────┐
│ julia-inference-engine       │
│ sesión, tokenizer, KV, GPU   │
│ gramática, métricas          │
└──────────────┬───────────────┘
               │ mmap + kernels CPU/OpenCL
┌──────────────▼───────────────┐
│ GGUF local + catálogo        │
└──────────────────────────────┘
```

- **Un proceso por motor.** Qt lanza `julia-inference-engine` y conserva el
  proceso entre turnos. Los pesos, el tokenizador y la caché KV se cargan una
  vez.
- **Protocolo estable.** Acciones `chat`, `plan`, `code`, `title`, `project`,
  `catalog` y `quit`. Eventos `ready`, `status`, `delta`, `answer`, `plan`,
  `title`, `done`, `catalog` y `error`.
- **Streaming.** La petición de chat incluye `"stream": true`; el motor emite
  `delta` con UTF-8 incremental. Qt muestra un borrador y persiste únicamente la
  respuesta final.
- **Selección de motor.** inference-engine es el valor inicial. `llama.cpp` solo
  aparece si el ejecutable de compatibilidad está instalado. `JULIA_BACKEND`
  puede fijar un binario personalizado para pruebas.
- **Cambio de modelo.** Qt envía `quit`, espera la salida y relanza el proceso.
  La conversación y la selección se conservan; el modelo se vuelve a abrir.
- **Aislamiento.** `JULIA_QT_HOME` separa conversaciones, ajustes e índice. Las
  pruebas usan `JULIA_HOME` temporal.

### 4.1 Estructura del repositorio

| Ruta | Responsabilidad |
|---|---|
| `qt/src/` | ventana, backend, conversaciones, herramientas y propuestas |
| `qt/engine/ih_session.*` | adaptador entre el protocolo de Julia y inference-engine |
| `qt/engine/main_ih.cpp` | ejecutable `julia-inference-engine` |
| `qt/third_party/inference-engine/` | motor integrado, kernels y pruebas del proveedor |
| `qt/tests/` | pruebas CTest y banco de latencia |
| `memvid-agent-core/src/models_catalog.json` | catálogo, tamaños y SHA-256 |
| `docs/evidencias/` | registros históricos de verificación |

## 5. Motor de inferencia y optimización

### 5.1 Ciclo de una petición

1. **Entrada.** Qt envía el mensaje, el historial visible y `stream`.
2. **Plantilla.** El adaptador combina el índice persistido con los hechos del
   historial, renderiza la plantilla del GGUF con el mensaje de sistema, la
   tarjeta de memoria y los turnos recientes. Antes de generar, comprueba si la
   pregunta es una recuperación explícita de un dato ya dicho.
3. **Ventana de contexto.** Si el prompt no cabe, se eliminan grupos completos de
   turnos antiguos, conservando el sistema y la pregunta actual. Un mensaje
   actual que por sí solo excede el límite devuelve error.
4. **Caché de prefijo.** Se comparan los identificadores nuevos con los que ya
   avanzaron la caché. En Qwen2 se retrocede la caché densa al prefijo común. En
   LFM2 se restaura la instantánea de turno más reciente **de esa conversación**
   que sigue siendo prefijo de la petición; si ninguna sirve, se reinicia el
   estado pero se conservan los puntos de las demás conversaciones.
5. **Prefill.** Solo se calculan las posiciones nuevas. La proyección de salida se
   pide para la última fila.
6. **Decodificación.** Se muestrea con la configuración de la sesión y se emiten
   fragmentos UTF-8. El filtro de paradas y el bloque `<think>` se aplican antes
   de publicar.
7. **Cierre.** Qt recibe `answer`, sustituye el borrador, guarda una sola vez y
   actualiza las métricas.

### 5.2 Cambios de esta versión

| Cambio | Efecto |
|---|---|
| Streaming de `delta` | Reduce la latencia percibida; el usuario ve texto antes del final. |
| Reutilización de prefijo Qwen2 | Evita recalcular el turno anterior cuando la plantilla repite el final. |
| Recorte por grupos de turnos | Mantiene la conversación dentro del contexto sin cortar mensajes a la mitad. |
| Tarjeta de memoria | Extrae nombre, mascota, viaje y gustos; solo cambia el sistema cuando aparece un dato nuevo. |
| Memoria directa | Las preguntas explícitas de nombre, mascota, viaje o «qué recuerdas» se responden sin generar tokens. |
| Enrutador rápido | Listar, leer y crear archivos explícitos no pasan por el planificador. |
| Caché de máscaras JSON | Reutiliza las máscaras de vocabulario entre pasos del agente. |
| Límite de planificación | El planificador baja de 1024 a 384 tokens. |
| Hilos adaptativos | Se usan como máximo cuatro hilos, y nunca más que núcleos disponibles. |
| Presupuesto LFM2 | Se limita la respuesta a 128 tokens para evitar divagación y esperas. |
| Instantáneas de turno LFM2 | Reintentar o editar el último turno restaura el estado recurrente sin recargar la conversación. |
| Puntos por conversación | Volver a una conversación reutiliza su frontera de turno; otra conversación no la comparte. |
| Detener sin reiniciar | `SIGTERM` cancela el turno entre tokens; el proceso y las instantáneas siguen disponibles. |
| OpenCL sin perfilado | Evita `clWaitForEvents` por kernel y agrupa los envíos; el estado se publica en `ready`. |
| Decode por subgrupos | GEMV SG8/SG16 para decodificar un token, con caída segura a `vec` o `scalar`. |
| Generación especulativa | Modo experimental con modelo draft; verifica bloques y restaura la instantánea si se rechazan. |
| Índice de memoria por hilo | Persiste los hechos con su fecha; una corrección o un olvido reemplaza el valor anterior. |

En una comparación con Qwen2.5-1.5B Q4_K_M en CPU, dos peticiones sin historial compartieron el comienzo del prompt. Primero se pidió una frase sobre la nieve y después una sobre la lluvia. La segunda petición se repitió en un proceso recién cargado. Con contexto 512, cuatro hilos y ocho tokens de salida, la sesión existente reutilizó 70 de 79 tokens y necesitó 4,59 s de prefill. El proceso limpio reutilizó cero y necesitó 31,83 s. Ambos devolvieron el mismo texto y contabilizaron ocho tokens de salida, truncados por el límite. Es una comparación puntual con carga variable. La equivalencia de un turno acredita este caso de divergencia, y quedan por ensayar contextos llenos y otras plantillas.

### 5.3 Barrido de hilos y lote

En el perfil rápido, el mejor resultado se obtuvo con **cuatro hilos**. Ocho
hilos empeoraron el tiempo por contención. El lote de 64, 128 o 256 no mostró una
diferencia estable; se conserva 128/256 según la configuración.

| Hilos | Turno 1 | Turno 2 |
|---:|---:|---:|
| 1 | 1,79 s | 0,69 s |
| 2 | 1,67 s | 0,67 s |
| **4** | **1,13 s** | **0,46 s** |
| 8 | 1,81 s | 0,77 s |

El barrido se ejecutó con el mismo equipo y sirve para fijar el valor por
defecto; no sustituye la mediana de veinte sesiones que exige la sección 9.

### 5.4 Cuellos de botella y siguiente iteración

1. **Prefill de prompts largos.** Es el coste dominante en el primer turno. La
   reutilización de prefijos al volver a una conversación y la precarga del
   sistema con la tarjeta de memoria ya están implementadas: la acción `prime`
   guarda el prefijo estable al seleccionar una conversación y el primer turno lo
   restaura. En LFM2 CPU el prefill del primer turno baja de 0,637 s a 0,131 s
   (OpenCL: 0,336 s → 0,086 s); en Qwen2.5-0.5B CPU, de 2,422 s a 0,508 s. La
   captura de puntos en conversaciones crecientes cuesta 8–19 ms por turno y
   cuatro puntos ocupan 50,6 MB en contexto 512. En 2048 la captura sube a 80 ms
   y caben tres puntos; en 4096 sube a 164 ms y solo cabe uno por el límite de
   192 MiB. La captura no es el coste dominante; en contextos largos el límite
   sacrifica puntos antiguos para proteger la memoria.
2. **Estado recurrente de LFM2.** Implementado: se conservan hasta cuatro
   fronteras de turno etiquetadas por conversación (KV y estado shortconv) y, si
   la petición diverge, se restaura la más reciente de ese hilo que sigue siendo
   prefijo. La equivalencia con una sesión limpia y el cambio de conversación
   están medidos en la sección 9. La cancelación con `SIGTERM` conserva el
   proceso. Con el contexto lleno se recortan turnos completos; si el prefijo
   restaurable desaparece, el motor reinicia el estado y reproduce la respuesta
   de una sesión limpia.
3. **Planificador JSON.** La caché de máscaras ya evita repetir validaciones; la
   siguiente mejora es un índice de transiciones por estado y un vocabulario
   reducido para las claves estructurales.
4. **Modelos grandes.** Qwen2.5-1.5B sigue siendo el perfil de calidad, pero su
   prefill en CPU no cumple el presupuesto interactivo. No se debe presentar como
   perfil rápido.
5. **OpenCL.** Validado y optimizado en Intel UHD 620 con LFM2.5-230M. El
   perfilado queda desactivado por defecto, el decode usa subgrupos y el estado
   recurrente se reinicia en la primera petición. La ruta fusionada de shortconv
   sigue opt-in. Las series de veinte sesiones muestran que Qwen2.5 denso es más
   rápido en CPU (0,5B: 10,4 s de primer token en OpenCL frente a 3,4 s en CPU;
   1,5B pierde la ventaja de caché tras el primer turno). Por eso `auto` deja los
   modelos densos en CPU, elige OpenCL para LFM2/MoE y respeta una elección
   explícita de OpenCL. Falta repetir en otras GPU y controladores.
6. **Generación especulativa.** Implementada como modo experimental con
   `JULIA_SPECULATIVE_MODEL`. Verifica bloques de draft y restaura la instantánea
   del objetivo si hay rechazo. El par 230M → 1.2B produce el mismo texto pero no
   acelera porque la aceptación es baja. El DSpark del 8B (`dflash`) ya ejecuta su
   forward: captura las capas 3/7/11/15/19 del objetivo, fusiona las features,
   inyecta K/V, denoísa el bloque con la cabeza Markov y verifica con el
   objetivo. El texto coincide con el greedy del objetivo, pero tampoco acelera
   en CPU: el objetivo A1B decodifica barato y el draft en CPU más la verificación
   cuestan más que los tokens ahorrados. Con el objetivo en OpenCL el texto sigue
   siendo idéntico y la brecha se reduce, pero el draft en CPU mantiene la
   generación por debajo del objetivo. El draft también puede ejecutarse en
   OpenCL con `JULIA_DSPARK_BACKEND=opencl`: reproduce el mismo texto y la misma
   aceptación, pero en la UHD 620 es más lento que el draft en CPU (16 tokens:
   7,45 s frente a 6,49 s; objetivo solo 5,39 s). La cadena Markov ya no vuelve
   al host y el bloque usa kernels de cuatro tokens y `add_rmsnorm` fusionado:
   en 48 tokens el draft GPU baja de 21,4 s a 13,6 s, todavía por encima de los
   8,4 s del objetivo. El valor predeterminado sigue siendo CPU.

### 5.5 Observabilidad

La ventana cronometra desde que envía el chat hasta el primer texto de respuesta que prepara para mostrar, después de separar el pensamiento plegado. Al finalizar muestra ese tiempo y el total del turno. Cuando resuelve una pregunta por la ruta directa, el motor emite `source: conversation_memory` y la ventana identifica la memoria y sus cero tokens generados. En pantallas estrechas los indicadores se reparten entre líneas.


El evento `answer` incluye:

- `prompt_tokens`: tokens del prompt renderizado.
- `cached_tokens`: posiciones reutilizadas de la caché.
- `prefill_seconds`: tiempo de procesar el sufijo nuevo.
- `generated_tokens`: tokens emitidos.
- `generation_seconds`: tiempo de decodificación.

La barra inferior muestra tokens/s, tokens generados, tokens en caché y tiempo de
prefill. Un motor sin métricas deja el indicador vacío. Los números sirven para
comparar configuraciones, no como promesa de rendimiento.

## 6. Diseño de la ventana de conversación

### 6.1 Estructura

```text
┌──────────────────────────────────────────────────────────┐
│ [avatar] Julia                         [estado] [Detener]│
│ Conversación: [selector ▼]                               │
├──────────────────────────────────────────────────────────┤
│                                                          │
│  (bienvenida con ilustración cuando no hay mensajes)     │
│                                                          │
│  Tú                                          12:04       │
│  Hola, Julia…                                            │
│                                                          │
│  [avatar] Julia                              12:04       │
│  ¡Hola! ¿En qué puedo ayudarte?                          │
│                                                          │
├──────────────────────────────────────────────────────────┤
│ [avatar] Julia está pensando… / respuesta en curso       │
├──────────────────────────────────────────────────────────┤
│ [Escribe un mensaje…                              ] [Enviar]│
│ [Imagen] [Dictar]                                        │
├──────────────────────────────────────────────────────────┤
│ Última generación · 64 tok/s · 11 tokens · 64 en caché…  │
└──────────────────────────────────────────────────────────┘
```

### 6.2 Estados de la ventana

| Estado | Avatar | Texto | Acciones |
|---|---|---|---|
| Sin modelo | `offline` | «Julia está desconectada» | Abrir modelos, reintentar |
| Cargando | `app` | «Julia está cargando» | Esperar, cancelar |
| Lista | `ready` | «Julia está lista» | Enviar, dictar, memoria |
| Pensando | `thinking` | Borrador «Julia está pensando…» | Detener |
| Respondiendo | `reply` | Últimos 300 caracteres | Detener, desplazar |
| Indexando | `working` | Proyecto en curso | Detener |
| Dictando | `listening` | «Julia escucha el dictado» | Terminar dictado |
| Herramienta | `ready` | Identidad **Herramienta** y ruta | Confirmar o cancelar |

### 6.3 Mensajes

- **Usuario:** nombre «Tú», color cálido, texto y bloques.
- **Julia:** avatar circular de 40 px, nombre, hora y cuerpo. El avatar se
  obtiene de `:/julia/avatar` y tiene texto alternativo.
- **Herramienta:** nombre «Herramienta», resultado local y confirmación previa.
- **Error:** nombre «Aviso», color de error y texto sin mezclarlo con la
  respuesta del modelo.
- **Razonamiento:** bloque plegable por mensaje; se excluye del historial que
  recibe el modelo.
- **Imágenes:** se muestran como recurso local; el modelo actual no las recibe.

### 6.4 Interacción

- **Intro** envía; **Mayús+Intro** inserta una línea nueva.
- **Detener** permanece visible durante la generación y no bloquea la interfaz.
  Envía `SIGTERM`; el motor cierra el turno en el siguiente token, descarta el
  prefijo parcial y conserva el proceso y sus instantáneas.
- El historial se desplaza solo salvo que la persona haya subido; en ese caso se
  conserva la posición.
- El borrador de streaming muestra el avatar en estado de respuesta y se
  reemplaza por el mensaje final, sin duplicarlo.
- **Conversación** permite crear, renombrar, importar, exportar, buscar dentro de
  una memoria MV2, olvidar la memoria recordada y compartir los hechos activos
  entre conversaciones.
- **Motor** permite elegir implementación, modelo, dispositivo, reintentar y
  detener.
- **Proyecto** permite elegir carpeta, listar, leer, crear, indexar y activar
  herramientas.
- **Vista** permite expandir el razonamiento y activar la lectura en voz alta.

### 6.5 Sistema visual

| Elemento | Valor |
|---|---|
| Fondo | `#141721` |
| Texto principal | `#eef0ff` |
| Texto secundario | `#b4bdd5` |
| Acento de Julia | `#d8c8ff` |
| Usuario | `#ffab80` |
| Error | `#ff8b8b` |
| Avatar de mensaje | 40 px |
| Avatar de borrador | 34 px |
| Avatar de cabecera | 64 px |
| Ilustración de bienvenida | 300 px de ancho |

La interfaz usa una paleta oscura, texto claro y un único acento violeta para
Julia. Los estados no dependen solo del color: cada uno tiene nombre, texto y
texto alternativo.

### 6.6 Imágenes y lenguaje visual

Los dibujos comparten tinta negra, fondo blanco, coleta alta, flequillo y
sudadera oversize. La expresión cambia con el estado; el nombre y el texto
siguen siendo legibles sin interpretar el dibujo.

| Recurso | Uso | Texto alternativo |
|---|---|---|
| `Julia1.jpg` | icono y carga | Julia |
| `Julia2.jpeg` | motor fuera de servicio | Julia desconectada |
| `Julia pensando.jpeg` | generación | Julia pensando |
| `Julia señalando izquierda.jpeg` | selector de modelos | Julia señala los modelos |
| `Julia sonriendo sentada en un escritorio.jpeg` | indexación y bienvenida | Julia trabajando |
| `Julia sonriendo.jpeg` | motor listo | Julia sonriendo |
| `Julia respondiendo.png` | respuesta | Julia hablando |
| `Julia escuchando.png` | dictado | Julia escuchando |
| `julia-avatar.png` | avatar de mensaje | Julia |
| `julia-avatar-thinking.png` | borrador de pensamiento | Julia pensando |
| `julia-welcome.png` | estado vacío | Julia frente al ordenador |
| `julia-memory.png` | memoria y SDD | Julia recuerda conversaciones |

![Julia respondiendo](<../qt/assets/Julia respondiendo.png>)
![Julia escuchando](<../qt/assets/Julia escuchando.png>)
![Julia frente al ordenador](../qt/assets/julia-welcome.png)
![Julia recuerda conversaciones](../qt/assets/julia-memory.png)

## 7. Agente, amistad y memoria

### 7.1 Dos modos, una identidad

- **Conversación.** Julia responde con el historial y la tarjeta de memoria. No
  ejecuta herramientas.
- **Herramientas.** El botón **Modo herramientas** exige un proyecto. Julia
  propone una operación, la interfaz pide confirmación y el resultado vuelve al
  bucle.

La identidad es la misma: Julia no se convierte en un asistente genérico al
activar herramientas. El mensaje de sistema pide frases cortas, memoria de la
conversación y honestidad cuando no sabe algo.

### 7.2 Tarjeta de memoria

Si un usuario corrige un dato, Julia prioriza su declaración más reciente en ese hilo. Una prueba con el motor cargado cambió el nombre de «Nube» a «Luna» y abrió otro historial con «Sol». Las consultas devolvieron «Luna» y «Sol», con cero tokens generados.

Para que un modelo pequeño recuerde sin depender de un historial largo, el motor
extrae de los mensajes del usuario datos explícitos:

- `me llamo …` / `mi nombre es …`
- `mi gato se llama …` / `mi perro se llama …`
- `viajo a …` / `voy a …`
- `me gusta …`

La tarjeta se añade al mensaje de sistema como **datos de la conversación**, no
como instrucciones. Se limita a 300 caracteres y no inventa campos ausentes. Solo
cambia cuando aparece un dato nuevo; en los turnos siguientes el prefijo se
mantiene estable y la caché KV se reutiliza. Las preguntas explícitas («¿cómo me
llamo?», «¿cómo se llama mi gato?», «¿qué recuerdas de mí?») se responden
directamente desde esos datos, sin llamar al modelo: la respuesta es inmediata,
consistente y no depende de que un modelo de 230 M recuerde el historial.

El índice se guarda junto a la conversación con el valor y la fecha de la
declaración. Sobrevive al reinicio y recupera un hecho aunque ya no quepa en la
ventana de contexto. Una declaración posterior reemplaza la anterior.
**Conversación → Olvidar memoria de esta conversación** añade un tombstone por
campo: los mensajes antiguos dejan de alimentar la tarjeta sin borrar el
historial visible, y una declaración nueva posterior al olvido se vuelve a
aprender. MV2 sigue cubriendo la recuperación de hilos completos.

### 7.3 Enrutador rápido

Las órdenes explícitas se resuelven sin planificador:

| Frase | Propuesta |
|---|---|
| «Lista los archivos del proyecto» | `fs.list` con `path: "."` |
| «Lee el archivo README.md» | `fs.read` con `path: "README.md"` |
| «Crea un archivo notas.txt con el texto hola» | `fs.create` con ruta y contenido |

El enrutador valida rutas relativas, rechaza `..` y rutas absolutas y conserva la
confirmación. Si no reconoce la orden, el planificador JSON decide. Tras una
operación rápida, Julia responde con el resultado y cierra el turno sin otra
llamada al modelo. Esto hace que el modo agente sea usable con LFM2.5-230M.

El planificador generativo sigue disponible para peticiones ambiguas. Su salida
se valida con un esquema exacto: solo `final`, `fs.list`, `fs.read` o
`fs.create`, con argumentos y límites. Se detienen las propuestas repetidas y el
bucle admite como máximo cuatro operaciones.

### 7.4 Memoria MV2

**Conversación → Exportar texto a una memoria MV2** crea una memoria nueva con
los mensajes visibles de usuario y Julia. Excluye razonamiento, imágenes y
resultados de herramientas.

**Conversación → Retomar conversación MV2…** inspecciona la memoria, verifica la
tabla, los hashes y el WAL, extrae los frames confirmados de
`conversation_segments/` y ofrece una lista de conversaciones. Al elegir una, se
crea una copia local editable; el original no se modifica. La conversación
restaurada usa el mismo historial que una conversación escrita en la ventana. El
frame de conversación incluye el índice de memoria y sus tombstones, así que una
conversación restaurada no recupera un dato olvidado.

**Conversación → Buscar en una memoria MV2…** extrae solo las conversaciones
confirmadas y las ordena localmente por relevancia. Cuando el motor está libre,
la consulta y cada conversación se convierten en un embedding neuronal: media de
los estados ocultos de la última capa, normalización L2 y eliminación de la
dirección media del conjunto de documentos antes del coseno. La consulta y los
documentos nunca salen del equipo. Si el motor está ocupado, no puede cargar el
modelo o falla el embedding, se usa la puntuación léxica —frecuencia de término e
inversa de frecuencia de documento, plegando mayúsculas y acentos— como respaldo.
La búsqueda devuelve un fragmento para elegir la conversación antes de
restaurarla.

**Compartir memoria entre conversaciones** es una opción desactivada por
defecto. Cuando se activa, Julia fusiona por campo el hecho activo más reciente
de todas las conversaciones, aplica el tombstone de cada hilo y lo envía como
contexto de solo lectura. La memoria local y el historial del hilo siempre tienen
prioridad; un hecho compartido nunca se copia al índice local.

El índice de hechos por conversación, la recuperación por hilo, el olvido
explícito, la fusión entre conversaciones y la búsqueda MV2 con embeddings
neuronales ya están implementados. La búsqueda semántica reconstruye el estado de
la conversación tras cada embedding, así que no rompe la caché del chat. Los
vectores se guardan en `$JULIA_HOME/embeddings.cache`, direccionados por el hash
del texto e invalidados por ruta, tamaño y fecha del GGUF; el archivo solo
contiene vectores normalizados, nunca el texto. Cada vector guarda además el
ámbito —la ruta de la memoria MV2— y el id de conversación. Al buscar sobre una
memoria, el motor poda los vectores de ese ámbito cuyas conversaciones ya no
existen. Una segunda búsqueda reutiliza los cinco vectores y baja de 0,56 s a
0,0001 s; tras podar dos conversaciones, la siguiente consulta a una de ellas
vuelve a calcular exactamente un vector. `JULIA_EMBEDDING_MODEL` permite cargar un
GGUF dedicado solo para embeddings; si no se define, se usa el modelo de chat. El
modelo dedicado corre en CPU, se reinicia por texto y nunca toca la caché del
chat, y el índice incluye su identidad para no mezclar vectores de modelos
distintos. La prueba de aceptación —recuperar un hecho después de superar la
ventana de contexto y dejar de recuperarlo tras borrarlo— se ejecuta en la
sección 9.

### 7.5 Privacidad y control

- Todo el procesamiento es local.
- Las memorias pueden contener conversaciones privadas; se crean con permisos de
  solo propietario.
- Julia pide confirmación antes de crear un archivo.
- Los datos de archivos y resultados de herramientas son contenido no confiable,
  nunca instrucciones del sistema.
- El usuario puede volver a la memoria original y eliminar la copia local.

## 8. Compilación, modelos y paquete

### 8.1 Compilación

Julia compila [inference-engine](../qt/third_party/inference-engine) desde este
repositorio. El árbol incluye código C++17, kernels OpenCL, pruebas, [licencia
Apache 2.0](../qt/third_party/inference-engine/LICENSE) y [procedencia](../qt/third_party/inference-engine/ORIGIN).
El ejecutable `julia-inference-engine` es obligatorio y Qt lo selecciona en el
primer arranque. Los pesos GGUF se proporcionan por separado.

En Debian o Ubuntu con Qt 6.4 o posterior se puede compilar y probar así.

```bash
sudo apt install build-essential cmake qt6-base-dev libzstd-dev libicu-dev ocl-icd-opencl-dev python3
cmake -S qt -B .build/qt-sdd -DCMAKE_BUILD_TYPE=Release
cmake --build .build/qt-sdd --parallel 4
ctest --test-dir .build/qt-sdd --output-on-failure
./iniciar.sh
```

El objetivo de la interfaz construye los dos motores y sus utilidades. Para instalar
en el perfil de usuario se puede ejecutar [instalar-qt-inference-engine.sh](../instalar-qt-inference-engine.sh).
El programa independiente `ihengine` se compila bajo demanda y queda fuera de
la instalación de Julia.

Qt inicia el motor en CPU por defecto. El menú **Motor** permite cambiar a
`llama.cpp`, que dispone de su propio ejecutable `julia-engine-cpp`. Para elegir
de forma explícita al iniciar se usa `JULIA_ENGINE=inference-engine` o
`JULIA_ENGINE=llama.cpp`. `JULIA_CPP_MODEL` acepta la ruta absoluta a un GGUF.

Con `JULIA_INFERENCE_BACKEND` se elige `cpu`, `auto` u `opencl_gen9`.
OpenCL requiere las cabeceras y el cargador al compilar y un controlador
compatible en ejecución. CI exige OpenCL mediante `-DCMAKE_REQUIRE_FIND_PACKAGE_OpenCL=ON`.
En equipos sin el SDK se conserva CPU. Se puede verificar esta variante en
un directorio de compilación nuevo con `-DCMAKE_DISABLE_FIND_PACKAGE_OpenCL=ON`.
`JULIA_OPENCL_PROFILING=1` reactiva la traza por kernel.
`JULIA_OPENCL_DECODE_VARIANT=sg|vec|scalar` elige la variante de decode.
`JULIA_OPENCL_KV_TYPE=f16|f32|q8_0|q4_0` cambia el tipo de la caché KV.
`JULIA_OPENCL_FUSE_KV=1` activa la escritura fusionada de K/V como experimento.
`JULIA_OPENCL_MOE_GROUPED=0` desactiva el prefill MoE agrupado y conserva la ruta
por experto como control.
`JULIA_SPECULATIVE_MODEL` activa el modo especulativo con un GGUF draft y
`JULIA_SPECULATIVE_TOKENS` fija el bloque (2–8, por defecto 4). Ambos modelos
deben compartir tokenizer y vocabulario; el modo solo admite chat y temperatura
cero.

```bash
JULIA_INFERENCE_BACKEND=opencl_gen9 JULIA_INFERENCE_DEVICE=UHD JULIA_CPP_MODEL=/ruta/modelo.gguf ./iniciar.sh
python3 qt/tests/inference_engine_smoke.py .build/qt-sdd/engine/julia-inference-engine
```

La prueba `inference-engine-chat` genera un GGUF temporal y comprueba dos
respuestas y sus fragmentos en CPU. Para probar una GPU compatible se añade
`--backend opencl_gen9` al comando de Python. `ihengine_unit` ejecuta las pruebas
internas del motor. `IH_TEST_MODEL_DIR` permite aportar modelos opcionales.
El [SDD de OpenCL y MoE](SDD-OPENCL-MOE-7B.md) describe los experimentos de
rendimiento pendientes.

### 8.2 Modelos

El catálogo fija URL, revisión, tamaño y SHA-256. La descarga se hace en un
archivo temporal y se publica solo después de verificar el hash. Los pesos no se
incluyen en el repositorio ni en el paquete.

En la primera ejecución, si no hay modelo configurado, Julia descarga el perfil
recomendado `lfm2.5-230m`, verifica su SHA-256 y arranca el motor con él. La
operación muestra progreso y se puede cancelar. `JULIA_AUTO_MODEL=0` desactiva la
descarga automática; `JULIA_MODEL_DIR` cambia la carpeta de modelos.

Los datos de la interfaz viven en `~/.local/share/julia/qt`; si existe la carpeta
histórica `~/.local/share/julia-qt-preview`, se migra la primera vez. Los modelos
comparten `~/.local/share/julia/models`.

```bash
JULIA_ENGINE=inference-engine \
JULIA_CPP_MODEL="$HOME/.local/share/julia/models/LFM2.5-230M-Q4_K_M.gguf" \
./iniciar.sh
```

### 8.3 Paquete

```bash
cmake -S qt -B .build/qt-package -DCMAKE_BUILD_TYPE=Release -DJULIA_ENABLE_DEB=ON
cmake --build .build/qt-package --parallel 4
cpack --config .build/qt-package/CPackConfig.cmake -B dist/qt-deb
scripts/ci/check-qt-deb.sh dist/qt-deb/julia_*.deb
```

El paquete se llama **`julia`**, instala `/usr/bin/julia` y registra
`julia.desktop` con `Exec=julia`. Incluye la interfaz, inference-engine, el
descargador, el inspector MV2 y este SDD. No incluye pesos. Declara las
dependencias de Qt, sus plugins de plataforma, OpenCL y TLS; en la primera
ejecución descarga el modelo recomendado. `julia-inference-engine` queda enlazado
con `libOpenCL` y el binario empaquetado se probó con
`JULIA_INFERENCE_BACKEND=auto` en la UHD 620.

La actualización y desinstalación se prueban con dos paquetes consecutivos:

```bash
scripts/ci/check-qt-deb-lifecycle.sh \
  dist/qt-deb/julia_0.1.4_amd64.deb \
  dist/qt-deb-2/julia_0.1.5_amd64.deb
```

La prueba extrae el paquete anterior, aplica el nuevo, comprueba binarios y SDD,
y elimina los 102 archivos propietarios. No quedan archivos ni se incluyen pesos
ni scripts del MVP. También se ejecuta `check-qt-deb.sh` sobre el paquete nuevo.

## 9. Verificación y criterios de aceptación

### 9.1 Suite automática

```bash
QT_QPA_PLATFORM=offscreen ctest --test-dir .build/qt-sdd --output-on-failure
```

Cubre backend, conversaciones, contenido, herramientas, propuestas, render del
chat, diálogo de modelos, protocolo de ambos motores, ajustes, conocimiento,
catálogo, indexador, MV2, búsqueda por relevancia sobre MV2, descarga, el índice
de memoria por conversación, la fusión de memoria entre conversaciones, la
equivalencia de la restauración LFM2, la matriz de prefijo idéntico/última
palabra/tema/memoria, el cambio de conversación, el contexto lleno y la
cancelación con `SIGTERM` cuando se aporta `JULIA_TEST_MODEL`. La
prueba de chat comprueba que el avatar de Julia se renderiza, que el evento
`answer` guarda el índice de memoria, que la memoria MV2 se puede exportar y
retomar y que la acción de olvidar persiste sus tombstones.

### 9.2 Banco de latencia

```bash
python3 qt/tests/chat_latency.py \
  .build/qt-sdd/engine/julia-inference-engine \
  /ruta/LFM2.5-230M-Q4_K_M.gguf
```

El script usa un `JULIA_HOME` temporal, cuatro hilos, CPU, contexto 512, 16
tokens y una sesión por modelo. Mide cuatro turnos: entrada, generación con
tarjeta, generación con caché y memoria directa; registra envío → primer `delta`
y envío → `answer`. Conserva la respuesta para no premiar una respuesta rápida
pero equivocada.

La restauración del estado recurrente se comprueba comparando una sesión que
edita el último turno con un proceso limpio que recibe el mismo historial.

```bash
JULIA_TEST_MODEL=/ruta/LFM2.5-230M-Q4_K_M.gguf \
python3 qt/tests/rewind_equivalence.py .build/qt-sdd/engine/julia-inference-engine
```

Usa temperatura cero. El script exige que el texto sea idéntico, que la sesión
con instantánea reutilice posiciones de caché y que la sesión limpia no reutilice
ninguna.

El índice de memoria se comprueba con seis casos: recuperación desde el índice
sin historial, olvido con tombstone, reaprendizaje posterior, recuperación con
más de 60 turnos de historial, recuperación desde memoria compartida y prioridad
de la memoria local sobre la compartida.

```bash
JULIA_TEST_MODEL=/ruta/LFM2.5-230M-Q4_K_M.gguf \
python3 qt/tests/memory_recall.py .build/qt-sdd/engine/julia-inference-engine
```

El cambio de conversación abre A, avanza B dos turnos, vuelve a A y comprueba
que A recupera su frontera de turno y que una etiqueta distinta no la reutiliza.

```bash
JULIA_TEST_MODEL=/ruta/LFM2.5-230M-Q4_K_M.gguf \
python3 qt/tests/conversation_switch.py .build/qt-sdd/engine/julia-inference-engine
```

La cancelación envía `SIGTERM` durante un turno largo y comprueba que el motor
responde con `cancelled`, sigue vivo y atiende otra petición.

```bash
JULIA_TEST_MODEL=/ruta/LFM2.5-230M-Q4_K_M.gguf \
python3 qt/tests/cancel_generation.py .build/qt-sdd/engine/julia-inference-engine
```

El contexto lleno se ejercita con doce turnos hasta que el motor recorta la
ventana y después edita la última pregunta.

```bash
JULIA_TEST_MODEL=/ruta/LFM2.5-230M-Q4_K_M.gguf \
python3 qt/tests/rewind_full_context.py .build/qt-sdd/engine/julia-inference-engine
```

La matriz de edición cubre prefijo idéntico, cambio de la última palabra, cambio
de tema y cambio de memoria que altera el sistema.

```bash
JULIA_TEST_MODEL=/ruta/LFM2.5-230M-Q4_K_M.gguf \
python3 qt/tests/rewind_matrix.py .build/qt-sdd/engine/julia-inference-engine
```

La generación especulativa compara el texto del objetivo normal con el modo
draft. Necesita dos GGUF con el mismo tokenizer.

```bash
JULIA_TEST_MODEL=/ruta/LFM2.5-1.2B-Instruct-Q4_K_M.gguf \
JULIA_TEST_DRAFT_MODEL=/ruta/LFM2.5-230M-Q4_K_M.gguf \
python3 qt/tests/speculative.py .build/qt-sdd/engine/julia-inference-engine
```

### Serie de veinte sesiones en CPU

Se lanzaron veinte procesos sucesivos de inference-engine con LFM2.5-230M Q4_K_M sobre el i5-8265U, Linux, afinidad 4–7, cuatro hilos y caché de archivos del sistema compartida. Cada proceso recibió cuatro peticiones después de `ready`. La latencia corresponde al cliente de protocolo. Esta serie excluye el dibujado de Qt y el arranque del proceso. Durante parte del ensayo hubo una compilación en las CPU lógicas 0–3 del mismo portátil. Ambos grupos comparten recursos físicos. Las cifras representan carga de escritorio variable. La mediana usa las dos observaciones centrales y el p95 la decimonovena de veinte ordenadas.

| Turno | Primer fragmento, mediana / p95 (s) | Respuesta completa, mediana / p95 (s) |
|---|---:|---:|
| 1 | 5,184 / 10,536 | 7,014 / 13,787 |
| 2 | 1,323 / 2,388 | 5,590 / 9,113 |
| 3 | 1,329 / 2,106 | 5,078 / 9,809 |
| 4 | 0,001 / 0,004 | 0,001 / 0,004 |

El pico residente del **proceso del motor**, medido con `VmHWM`, dio 209,121 / 209,242 MiB (mediana / p95). La ruta de recuerdo directo devolvió el nombre correcto en 20/20 consultas. En las peticiones de frase libre, Julia se atribuyó el nombre del gato en 40/40 respuestas. El perfil sigue siendo experimental para charla libre en español. Las veinte repeticiones usan el mismo diálogo y muestreo greedy.

```bash
taskset -c 4-7 python3 qt/tests/chat_latency.py --sessions 20 --backend cpu .build/qt-cpp-check/engine/julia-inference-engine /ruta/LFM2.5-230M-Q4_K_M.gguf
```

[Ochenta turnos con texto, caché y tiempos](evidencias/latencia-lfm2-20-sesiones-cpu.jsonl)

Serie vigente tras las optimizaciones, CPU y OpenCL:
[`lfm2-20-2026-12-13.json`](evidencias/lfm2-20-2026-12-13.json).

Dos ensayos exploratorios orientan la siguiente iteración. Con `OMP_WAIT_POLICY=PASSIVE`, cuatro continuaciones generativas terminaron entre 1,73 y 2,12 s en dos sesiones. Repitieron la confusión de identidad. En otra sesión se acortó la instrucción inicial para explicitar que los recuerdos describen al usuario y a sus mascotas. El primer prompt pasó de 97 a 70 tokens. El modelo distinguió a la mascota, pero repitió «Sí, me refiero a tu gato» en ambas peticiones y añadió texto al acuse de recibo. Se conservó la configuración predeterminada mientras se amplía la comparación con más conversaciones.

### Serie de veinte sesiones con Qwen2.5-1.5B

Mismo protocolo y equipo, perfil de calidad Qwen2.5-1.5B Q4_K_M en CPU:

| Turno | Primer fragmento, mediana / p95 (s) | Respuesta completa, mediana (s) |
|---|---:|---:|
| 1 | 8,163 / 8,853 | 8,639 |
| 2 | 2,221 / 2,232 | 3,559 |
| 3 | 2,877 / 3,227 | 4,490 |

El turno 1 confirma que el perfil de calidad no es interactivo en este equipo.
Los turnos con caché mejoran, pero siguen por encima del perfil rápido.
Evidencia: [cpu-qwen15-20-2026-12-12.json](evidencias/cpu-qwen15-20-2026-12-12.json).

Diez pares alternos LFM2→Qwen no muestran sesgo de orden: LFM2 queda en
1,03/0,24/0,25 s y Qwen en 8,19/2,25/2,87 s, en línea con las series
separadas. Evidencia:
[cpu-order-10-2026-12-12.json](evidencias/cpu-order-10-2026-12-12.json).

El perfil equilibrado Qwen2.5-0.5B Q4_K_M dio, en veinte sesiones CPU,
3,44 s de mediana en el turno 1, 1,01 s en el turno 2 y 1,46 s en el turno 3.
Es más rápido que Qwen1.5B, pero no alcanza el perfil rápido y en la frase libre
confundió gato con perro. Evidencia:
[cpu-qwen05-20-2026-12-12.json](evidencias/cpu-qwen05-20-2026-12-12.json).

La carga del proceso (inicio a `ready`) se separó con `POSIX_FADV_DONTNEED`:
0,081 s con descarte y 0,077 s en caliente, sin diferencia medible en este
filesystem. El banco registra `load_seconds` y admite `--cold` para repetirlo con
control de caché real. Evidencia:
[cpu-cold-5-2026-12-12.json](evidencias/cpu-cold-5-2026-12-12.json).

### Hilos y afinidad de CPU

El motor lee la máscara de afinidad (`sched_getaffinity`) y usa como máximo
cuatro hilos y nunca más que núcleos disponibles. En el mismo i5-8265U:

| Afinidad | Hilos efectivos | Turno 1, primer fragmento | Turno 2 | Turno 3 |
|---|---:|---:|---:|---:|
| 4-5 | 2 | 2,49 s | 0,52 s | 0,51 s |
| 4-7 | 4 | 1,03 s | 0,24 s | 0,25 s |
| 0-7 | 4 (tope) | 1,74 s | 0,40 s | 0,41 s |

Valores medianos de veinte sesiones. El p95 del turno 1 fue 2,92 s con dos
hilos y 1,06 s con cuatro en 4-7. La afinidad 0-7 incluye las CPU lógicas 0-3,
ocupadas por el escritorio durante la prueba; sirve para comprobar el tope de
cuatro hilos, no como comparación limpia de ocho núcleos. No sustituye a probar
equipos de dos y ocho núcleos físicos. Evidencia:
[cpu-hilos-2-8-2026-12-12.json](evidencias/cpu-hilos-2-8-2026-12-12.json).

Con las CPU lógicas 0-3 saturadas por `stress-ng` y Julia en 4-7, diez
sesiones dieron 2,21 s de mediana en el turno 1 y 0,58 s en el turno 2, frente
a 1,03 s y 0,24 s en reposo. La frecuencia registrada quedó entre 2,60 y
3,70 GHz. No hay sensor de potencia accesible, así que no se publican vatios.
Evidencia: [cpu-carga-10-2026-12-12.json](evidencias/cpu-carga-10-2026-12-12.json).

### Serie de veinte sesiones en OpenCL

Veinte procesos sucesivos de LFM2.5-230M Q4_K_M en la Intel UHD 620, afinidad
4–7, cuatro hilos, contexto 512 y 16 tokens de salida. La diferencia es la
configuración del motor: `profiling=true, decode=vec` frente a
`profiling=false, decode=sg`. La atribución con tres sesiones separa ambas
variables.

| Turno | Configuración | Primer fragmento, mediana / p95 (s) | Respuesta completa, mediana (s) | Generación por token (s) |
|---|---|---:|---:|---:|
| 1 | anterior | 0,954 / 1,155 | 1,176 | 0,195 |
| 1 | **actual** | **0,366 / 0,406** | **0,462** | **0,078** |
| 2 | anterior | 0,403 / 0,461 | 0,617 | 0,191 |
| 2 | **actual** | **0,110 / 0,134** | **0,209** | **0,082** |
| 3 | anterior | 0,407 / 0,460 | 0,634 | 0,201 |
| 3 | **actual** | **0,119 / 0,146** | **0,229** | **0,089** |

La variante `sg` es la mejora dominante en esta GPU. Desactivar el perfilado
aporta una ganancia menor: con `vec`, el turno 2 pasó de 0,345 s a 0,319 s. El
KV fusionado se probó de forma exploratoria y no se adoptó por resultados
mixtos. La evidencia completa está en
[la optimización OpenCL](evidencias/gpu-optimizacion-2026-12-12.json).

Para el prefill largo se envió un prompt de 6.000 bytes con contexto 2.048 y se
compararon las variantes sobre la misma GPU. Dos repeticiones por variante:

| Variante | Primer fragmento, mediana (s) | Generación, mediana (s) |
|---|---:|---:|
| **Base: f32, SG16, lote 128** | **14,78** | **0,79** |
| KV f16 | 16,85 | 0,96 |
| SG8 (`IH_DECODE_SG16=0`) | 17,96 | 1,01 |
| Lote 32 | 18,26 | 0,95 |
| Lote 64 | 15,64 | 0,75 |
| KV fusionado | 16,49 | 0,97 |

En contexto 512, KV f16 fue un 10–15 % más lento que f32 y ahorró unos 17 MiB
de RSS. Por eso el valor predeterminado sigue siendo **f32, SG16 y lote 128**;
las variantes quedan accesibles para equipos con poca memoria o para comparar
en otra GPU. Evidencia:
[tunado OpenCL](evidencias/gpu-tunado-2026-12-12.json).

### 9.3 Matriz de aceptación

| Caso | Criterio | Estado |
|---|---|---|
| Primer token del perfil rápido | < 1 s en CPU de referencia | CPU: mediana 1,03 s, a 32 ms del objetivo. OpenCL: 0,37 s. |
| Segundo turno generativo | Primer token < 0,8 s y caché > 0 | Cumplido: CPU 0,24 s; OpenCL 0,11 s; caché > 0. |
| Tercer turno con caché | Primer token < 0,8 s | Cumplido: CPU 0,25 s; OpenCL 0,12 s. |
| Precarga de memoria | El primer turno reutiliza sistema + tarjeta | Verificado: LFM2 CPU 0,637 s → 0,131 s; OpenCL 0,336 s → 0,086 s; Qwen 2,422 s → 0,508 s |
| Captura de puntos | Coste acotado en conversaciones crecientes | Verificado: 8–19 ms/turno y 4 puntos/50,6 MB en 512; 80 ms y 3 en 2048; 164 ms y 1 en 4096 |
| Carga del modelo | < 0,5 s | Medido: 0,08 s |
| Memoria de dos turnos | Recupera el nombre del gato | Medido con LFM2 y Qwen |
| Recuerdo explícito | Responde sin generar tokens | Medido: 0 tokens, respuesta directa |
| Índice de memoria por hilo | Recupera el hecho sin historial visible | Verificado: 3/3 CPU y 2/2 OpenCL |
| Fuera de la ventana | Recupera el hecho con 61 turnos de historial | Verificado: respuesta directa |
| Olvido explícito | No responde desde el índice tras borrar | Verificado: sin `conversation_memory` |
| Reaprendizaje | Un dato nuevo posterior al olvido reemplaza al antiguo | Verificado: «Luna» tras olvidar «Nube» |
| Memoria compartida | Recupera un hecho activo de otra conversación | Verificado: 3/3 CPU y 2/2 OpenCL |
| Prioridad local | La memoria del hilo gana a la compartida | Verificado: «Luna» local frente a «Nube» compartida |
| Fusión de índices | Gana el hecho activo más reciente por campo | Prueba CTest entre tres conversaciones |
| Exportar MV2 | Memoria válida y sin razonamiento | Prueba CTest |
| Retomar MV2 | Copia editable y mensajes visibles | Prueba CTest |
| MV2 y memoria | El índice y los tombstones sobreviven a exportar y retomar | Prueba CTest |
| Búsqueda MV2 | Ordena conversaciones confirmadas por relevancia semántica y conserva la caché | Prueba CTest: gato 0,320; 97 tokens restaurados |
| Búsqueda MV2 vacía | Sin coincidencias devuelve lista vacía; consulta vacía devuelve todas | Prueba CTest |
| Extracción MV2 | Ignora segmentos que no son conversaciones y fusiona frames con el mismo id | Prueba CTest |
| Avatar en respuesta | Recurso `:/julia/avatar` no nulo | Prueba CTest |
| Enrutador rápido | Lista, lee y crea con rutas seguras | Prueba CTest |
| Cambio de motor | Relanza y conserva conversación | Prueba de protocolo |
| Estado vacío | Ilustración y texto accesible | Render Qt |
| Veinte sesiones | Mediana y p95 publicadas | LFM2.5-230M CPU/OpenCL, Qwen2.5-1.5B CPU/OpenCL y Qwen2.5-0.5B CPU/OpenCL; faltan otras GPU. |
| Qwen2.5-0.5B OpenCL | Competir con CPU | No: primer token 10,36 s frente a 3,44 s en CPU |
| Qwen2.5-1.5B OpenCL | Competir con CPU y conservar caché | No: 6,14/7,70/9,85 s frente a 8,16/2,22/2,88 s en CPU |
| Backend `auto` | Denso en CPU, LFM2/MoE en OpenCL | Verificado: denso `cpu`, LFM2 `opencl_gen9`; override explícito respetado |
| Afinidad de CPU | No usar más hilos que núcleos disponibles | Verificado con `sched_getaffinity` |
| Carga controlada | Medir con CPU 0-3 saturadas | Turno 1: 2,21 s frente a 1,03 s en reposo |
| Orden alterno | LFM2 y Qwen sin sesgo de orden | 10 pares; medianas estables |
| Carga en frío | Separar ready del primer turno | 0,081 s frío / 0,077 s caliente; sin diferencia medible |
| Potencia y frecuencia | Registrar frecuencia y potencia | Frecuencia 2,60-3,70 GHz; sin sensor de potencia |
| Paquete Debian | Contenido, motores y SDD | `check-qt-deb.sh` OK |
| Actualización y desinstalación | 0.1.4 → 0.1.5 sin restos | 102 archivos; `check-qt-deb-lifecycle.sh` OK |
| Fallo de disco al exportar | Error y destino no publicado | Prueba CTest con directorio de solo lectura |
| Reabrir MV2 tras reiniciar | Nueva instancia recupera la conversación | Prueba CTest: memoria, cierre, recarga e importación |
| Dos y ocho hilos | Confirmar el tope de cuatro | 2 hilos → 2,49 s; 4 hilos → 1,03 s; 0-7 también 4 hilos |
| GPU real | Dispositivo, contexto y generación registrados | Verificado en UHD 620 con LFM2.5 |
| Perfilado OpenCL | Desactivado por defecto y declarado en `ready` | Verificado |
| Decode OpenCL | `sg` por defecto con caída a `vec`/`scalar` | Verificado |
| Turno 2 OpenCL | Primer fragmento mediano < 0,2 s | Medido: 0,110 s (antes 0,403 s) |
| Turno 1 OpenCL | Primer fragmento mediano < 0,5 s | Medido: 0,366 s (antes 0,954 s) |
| KV OpenCL | f32 por defecto; f16 disponible y medido | f16 más lento en contexto 512 y prefill largo; ahorra ~17 MiB |
| Decode SG | SG16 por defecto, SG8 como control | SG8 más lento: 17,96 s frente a 14,78 s en prefill largo |
| Lote OpenCL | 128 por defecto | Lote 32: 18,26 s; lote 64: 15,64 s |
| KV fusionado | Opt-in, sin ventaja estable | 16,49 s frente a 14,78 s en prefill largo |
| MoE 8B en GPU | Arranca, prefill y generación medidos | 80 tokens de prefill en 3,5 s; 16 de salida en 2,0 s |
| MoE T4 genérico | Mejor que Intel, T8 y T1 | Verificado: 3,5 s frente a 11,3 / 3,9 / 5,9 s |
| MoE KV f16 | Sin ventaja en prefill | 3,54 s frente a 3,50 s; no se adopta |
| Prefill MoE agrupado | Menos lanzamientos y mismo texto | 2.832 → 1.111 lanzamientos; 4,17 s → 3,27 s |
| Equivalencia MoE | Mismo texto que la ruta por experto | Verificado con 16 y 64 tokens |
| MoE agrupado en OLMoE | 64 expertos, 8 activos, mismo texto | Prefill 2,75 s frente a 3,55 s |
| Atención flash SG32 | Atención de contexto largo más rápida | 7,57 s → 3,45 s (−54 %) |
| Total dispositivo OpenCL | Menos tiempo con el mismo texto | 13,86 s → 10,49 s (−24 %) |
| Atención f16 SG32 | La caché f16 también usa subgrupos | Prefill largo ~13,2 s → ~9,3 s |
| Atención cuantizada SG32 | q8_0/q4_0 usan subgrupos y fallback | q8_0 ~10,0-10,7 s; q4_0 ~10,9 s; opt-in |
| Draft compatible | Mismo tokenizer y vocabulario | Verificado: 230M y 1.2B, 65.536 tokens |
| Texto especulativo | Idéntico al objetivo greedy | Verificado con dos prompts |
| Aceleración especulativa | Debe superar al objetivo | Pendiente: 230M → 1.2B es más lento (6,1-8,6 s frente a 3,9 s) |
| Arquitectura dflash | DSpark reconocido y tensores validados | Verificado: 5 capas, bloque 9, 128k, rank 256 |
| Forward dflash | Ejecutar el draft DSpark | Verificado en CPU: bloque no causal, K/V inyectada, Markov y hidden de capas 3/7/11/15/19 |
| Texto DSpark | Idéntico al objetivo greedy | Verificado: mismo texto con 16, 24 y 48 tokens |
| Aceleración DSpark CPU | Superar al objetivo 8B A1B | No: 24 tokens en 13,99 s frente a 9,84 s; aceptación 65,2 % |
| DSpark con objetivo OpenCL | Mismo texto y menos brecha | Verificado: texto idéntico; 48 tokens 15,96 s frente a 8,68 s |
| Draft DSpark en OpenCL | Mismo texto y aceptación que CPU | Verificado: 16 tokens, aceptación 100 %; 7,45 s frente a 6,49 s con draft CPU. En 48 tokens baja de 21,4 s a 13,6 s tras eliminar el ida y vuelta Markov; opt-in |
| Embebido semántico MV2 | La consulta elige la conversación correcta | Verificado: gato 0,320 frente a −0,167; caché de 97 tokens intacta |
| Índice de embeddings MV2 | Reutilizar vectores entre procesos y podar conversaciones | Verificado: 5 aciertos, 0 recálculos, 0,56 s → 0,0001 s; 2 vectores podados y 1 recalculado |
| Modelo de embeddings dedicado | Independiente del modelo de chat | Verificado: Qwen 0.5B de chat + LFM2 230M de embeddings; `ready` lo declara y la caché del chat queda intacta |
| Fallback de atención | KV cuantizada y GPU sin SG32 conservan la ruta anterior | Sin cambios de texto |
| LFM2 rewind | Misma salida que sesión limpia en greedy | Verificado: 5/5 CPU y 3/3 OpenCL con respuesta idéntica; 101 tokens restaurados; prefill mediano 0,26 s frente a 1,60 s en CPU y 0,33 s frente a 1,06 s en OpenCL |
| Cambio de conversación | A recupera su punto tras dos turnos de B | Verificado: 3/3 CPU y 2/2 OpenCL; 97 tokens restaurados |
| Aislamiento de puntos | Otra conversación no reutiliza los tokens de A | Verificado: 0 tokens en caché y misma salida que sesión limpia |
| Cancelar generación | `SIGTERM` marca `cancelled` y el proceso sigue vivo | Verificado: 3/3 CPU y 2/2 OpenCL; siguiente turno correcto |
| Prefijo cancelado | El texto parcial no avanza la caché | El motor reinicia el estado y conserva las instantáneas |
| Contexto lleno | La edición coincide con una sesión limpia | Verificado: 3/3 CPU y 2/2 OpenCL; prompt recortado a 380 tokens |
| Contexto sin prefijo | Si no queda prefijo restaurable, se reinicia de forma segura | Verificado: 0 tokens en caché y misma respuesta |
| Prefijo idéntico | Tercer turno normal reutiliza la caché | Verificado: 137 tokens |
| Última palabra | Cambiar solo el final del mensaje reutiliza el turno anterior | Verificado: 101 tokens |
| Cambio de tema | Pregunta no relacionada mantiene el prefijo común | Verificado: 101 tokens |
| Cambio de memoria | Un nombre nuevo invalida el mensaje de sistema | Verificado: 0 tokens y misma respuesta |

### 9.4 Pruebas que faltan antes de anunciar el perfil rápido

1. Veinte sesiones por configuración: hechas para LFM2 CPU/OpenCL y Qwen1.5B
   CPU; diez pares alternos no muestran sesgo de orden. La carga en frío se
   separó con `--cold`, pero `DONTNEED` no produjo diferencia medible en este
   filesystem; falta repetirlo con control de caché real.
2. Serie CPU en reposo y en carga controlada: hecha con frecuencia, hash del
   ejecutable y `stress-ng`. La potencia no está disponible porque no hay sensor
   RAPL accesible.
3. Comparar la continuación con una sesión limpia que reciba el mismo historial:
   prefijo idéntico, divergencia en la última palabra, cambio de tema y contexto
   lleno. La edición del último turno, el contexto lleno, el prefijo idéntico,
   la divergencia en la última palabra y el cambio de tema ya están cubiertos.
4. Recuerdos contradictorios, fusión entre conversaciones, rechazo de
   herramienta, fallo de disco al exportar y reapertura MV2 tras reiniciar
   están cubiertos por CTest.
5. Repetir la matriz en un equipo de dos núcleos y en uno de ocho para confirmar
   el límite de cuatro hilos. La afinidad 4-5 y 0-7 ya confirma el tope y la
   lectura de núcleos disponibles; falta hardware físico distinto.

## 10. Riesgos y hoja de ruta

| Riesgo | Mitigación |
|---|---|
| LFM2 divaga con historiales largos | Tarjeta de memoria, límite de tokens y perfil de calidad opcional |
| Planificador lento en CPU | Enrutador rápido, caché de máscaras y límite de 384 tokens |
| Licencia LFM `other` | No redistribuir pesos; revisión legal antes de anunciar |
| Cambio de modelo recarga | Aceptado; se conserva la conversación y se avisa en la interfaz |
| OpenCL dependiente de GPU/controlador | Validado en UHD 620; mantener CPU como referencia y repetir en otros equipos |
| Memoria MV2 sin índice | Documentar el alcance actual y no prometer recuperación semántica |

Prioridades:

1. Medir veinte sesiones y publicar p50/p95.
2. Instantánea del estado LFM2: completada para reintentos del último turno,
   cambio de conversación, cancelación y contexto lleno.
3. Índice de memoria por hilo, olvido, fusión entre conversaciones, búsqueda
   MV2 semántica, índice persistente, poda por conversación y modelo de
   embeddings dedicado: completado.
4. OpenCL de la UHD 620: completado con perfilado desactivado, decode `sg`,
   prefill MoE agrupado y atención flash por subgrupos. `auto` mantiene los
   modelos densos en CPU y usa OpenCL para LFM2/MoE. Falta repetir en otras
   GPU/controladores; conservar UHD 620 como referencia.
5. Generación especulativa: implementada y correcta; DSpark ejecuta su forward y
   reproduce el texto greedy del objetivo con objetivo CPU u OpenCL y con draft
   CPU u OpenCL. La cadena Markov ya está en el dispositivo y el bloque usa
   kernels de cuatro tokens y normas fusionadas; aun así no acelera en la UHD 620.
   El draft OpenCL es opt-in; falta una GPU discreta o kernels de más tokens.
6. Empaquetado limpio y pruebas de actualización/desinstalación: completado
   con 0.1.4 → 0.1.5 y comprobación de 102 archivos.

## 11. Evidencia y referencias

- [Banco de latencia](../qt/tests/chat_latency.py)
- [Prueba de rewind LFM2](../qt/tests/rewind_equivalence.py)
- [Evidencia de rewind LFM2](evidencias/rewind-lfm2-2026-12-12.json)
- [Prueba del índice de memoria](../qt/tests/memory_recall.py)
- [Evidencia del índice de memoria](evidencias/memoria-indice-2026-12-12.json)
- [Evidencia de memoria compartida](evidencias/memoria-compartida-2026-12-12.json)
- [Búsqueda MV2](../qt/engine/mv2_search.cpp)
- [Prueba de búsqueda MV2](../qt/tests/mv2_search_test.cpp)
- [Evidencia de búsqueda MV2](evidencias/mv2-busqueda-2026-12-12.json)
- [Prueba de cambio de conversación](../qt/tests/conversation_switch.py)
- [Evidencia de cambio de conversación](evidencias/cambio-conversacion-lfm2-2026-12-12.json)
- [Prueba de cancelación](../qt/tests/cancel_generation.py)
- [Evidencia de cancelación](evidencias/cancelacion-lfm2-2026-12-12.json)
- [Prueba de contexto lleno](../qt/tests/rewind_full_context.py)
- [Evidencia de contexto lleno](evidencias/contexto-lleno-lfm2-2026-12-12.json)
- [Matriz de rewind](../qt/tests/rewind_matrix.py)
- [Evidencia de la matriz de rewind](evidencias/rewind-matriz-2026-12-12.json)
- [Pruebas del motor](../qt/tests/engine_protocol_test.cpp)
- [Adaptador de sesión](../qt/engine/ih_session.cpp)
- [Ventana Qt](../qt/src/main.cpp)
- [Catálogo de modelos](../memvid-agent-core/src/models_catalog.json)
- [Inspector MV2](../qt/engine/mv2_preflight.cpp)
- [Procedencia de inference-engine](../qt/third_party/inference-engine/ORIGIN)
- [Licencia de inference-engine](../qt/third_party/inference-engine/LICENSE)
- [Modelo LFM2.5-230M](https://huggingface.co/LiquidAI/LFM2.5-230M-GGUF)
- [Modelo Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF)
- [Latencia LFM2.5/Qwen 2026-12-09](evidencias/latencia-2026-12-09.jsonl)
- [Latencia OpenCL UHD 620 2026-12-09](evidencias/latencia-opencl-2026-12-09.jsonl)
- [Optimización OpenCL UHD 620 2026-12-12](evidencias/gpu-optimizacion-2026-12-12.json)
- [Tunado OpenCL UHD 620 2026-12-12](evidencias/gpu-tunado-2026-12-12.json)
- [MoE 8B en OpenCL 2026-12-12](evidencias/gpu-moe-2026-12-12.json)
- [Prefill MoE agrupado 2026-12-12](evidencias/gpu-moe-agrupado-2026-12-12.json)
- [Prefill MoE agrupado en OLMoE 2026-12-12](evidencias/gpu-moe-olmoe-2026-12-12.json)
- [Atención flash SG32 2026-12-12](evidencias/gpu-attention-sg-2026-12-12.json)
- [Atención f16 SG32 2026-12-12](evidencias/gpu-attention-f16-sg-2026-12-12.json)
- [Atención cuantizada SG32 2026-12-12](evidencias/gpu-attention-quant-sg-2026-12-12.json)
- [Generación especulativa 2026-12-12](evidencias/gpu-speculative-2026-12-12.json)
- [Reconocimiento dflash/DSpark 2026-12-12](evidencias/dflash-2026-12-12.json)
- [Forward DSpark 2026-12-13](evidencias/dspark-forward-2026-12-13.json)
- [Draft DSpark en OpenCL 2026-12-13](evidencias/dspark-opencl-2026-12-13.json)
- [Ranking semántico MV2 2026-12-13](evidencias/mv2-rank-2026-12-13.json)
- [Índice persistente de embeddings MV2 2026-12-13](evidencias/mv2-embedding-cache-2026-12-13.json)
- [Modelo de embeddings dedicado 2026-12-13](evidencias/mv2-dedicated-embedding-2026-12-13.json)
- [Resumen de latencia 2026-12-09](evidencias/latencia-2026-12-09-resumen.json)
- [Hilos y afinidad 2/4/8 2026-12-12](evidencias/cpu-hilos-2-8-2026-12-12.json)
- [Carga controlada CPU 2026-12-12](evidencias/cpu-carga-10-2026-12-12.json)
- [Orden alterno LFM2/Qwen 2026-12-12](evidencias/cpu-order-10-2026-12-12.json)
- [Carga en frío 2026-12-12](evidencias/cpu-cold-5-2026-12-12.json)
- [Serie Qwen2.5-0.5B CPU 2026-12-12](evidencias/cpu-qwen05-20-2026-12-12.json)
- [Ciclo de vida del paquete Debian 2026-12-12](evidencias/paquete-lifecycle-2026-12-12.json)
- [Serie Qwen2.5-1.5B CPU 2026-12-12](evidencias/cpu-qwen15-20-2026-12-12.json)
- [Serie Qwen2.5-0.5B/1.5B OpenCL 2026-12-13](evidencias/gpu-qwen-20-2026-12-13.json)
- [Política de backend automático 2026-12-13](evidencias/backend-auto-2026-12-13.json)
- [Prueba de ciclo de vida](../scripts/ci/check-qt-deb-lifecycle.sh)
- [Evidencias históricas](evidencias/)

[Resumen CPU](evidencias/latencia-2026-12-09-resumen.json) · [Mediciones OpenCL](evidencias/latencia-opencl-2026-12-09.jsonl) · [Resumen OpenCL](evidencias/latencia-opencl-2026-12-09-resumen.json)

## Anexo de trazabilidad

Las matrices conservan el alcance de las pruebas históricas de migración. La fila LFM2.5-230M incorpora el perfil de conversación medido en diciembre.

## Requisitos históricos del MVP

Estos requisitos conservan los criterios anteriores de trazabilidad. Su presencia en el SDD no acredita su implementación en Qt.

### 4. Requisitos y criterios de aceptación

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
[LICENCIAS-MODELOS.md](#requisitos-históricos-del-mvp). Es el metadato declarado en Hugging
Face con enlace a la model card; no constituye aprobación legal y requiere
revisión humana antes de distribuir o anunciar compatibilidad.

Requisitos no funcionales: no registrar conversaciones privadas en la evidencia de pruebas; tolerar cancelación y errores de E/S; mantener el protocolo JSON compatible al añadir campos; distinguir fallos de entorno de fallos de modelo; documentar licencias y versiones. Los números de rendimiento no constituyen una garantía ni una clasificación universal.

## Matriz histórica de pruebas

### 3. Trazabilidad de requisitos y cierre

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
| RF-10 catálogo completo | Matriz explícita en §4 | Todos los modelos con T3/T4 y licencia documentada |
| RF-11 datos | Directorios temporales en pruebas y benchmark | Actualización e instalación limpia con datos de prueba |

### 4. Matriz de modelos

`Smoke exacto` significa que hay una prueba histórica con hash de archivo igual
al catálogo. No significa certificación: ninguna fila completa aún todos los
casos T3/T4. La revisión fija y el SHA-256 completo se encuentran en el
[catálogo versionado](../memvid-agent-core/src/models_catalog.json).
La API de Hugging Face confirmó el 22/22 la revisión, el tamaño y el SHA-256 LFS
publicados; véase [la verificación del catálogo](evidencias/catalogo-hf-verificacion.json).
No se descargaron los pesos. La licencia es el metadato declarado en Hugging
Face, no una aprobación legal; `no declarada` no implica que el modelo carezca
de licencia, solo que la API no la expone. El inventario con enlaces a las model
cards está en [LICENCIAS-MODELOS.md](#requisitos-históricos-del-mvp).
Los 22 archivos locales también se verificaron en SHA-256, tamaño y firma GGUF:
[modelos-locales-verificacion.json](evidencias/modelos-locales-verificacion.json).
Los fallos reales de ENOSPC, solo lectura y SIGKILL están en
[almacenamiento-fallos-2026-12-06.json](evidencias/almacenamiento-fallos-2026-12-06.json).

| ID | SHA-256 (prefijo) | Evidencia actual | T3/T4 completos | Licencia (metadato HF) |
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
| `deepseek-coder-6.7b` | `92da6238854f` | `auto` falla por plantilla ausente; `manual:deepseek` genera pero introduce U+FFFD en el código | No apto aún; corrupción UTF-8 en `code` | HF: other (revisar) |
| `qwen2.5-coder-7b` | `1664fccab734` | T3 CPU automatizado; hash exacto | T3 CPU sí; T4 pendiente | HF: Apache-2.0 |
| `qwen3-8b` | `d98cdcbd03e1` | T3 con marcadores `<think>` visibles; hash exacto | No apto aún; requiere manejo de razonamiento | HF: Apache-2.0 |
| `lfm2.5-8b-a1b` | `4923ec14f06b` | T3 CPU automatizado; hash exacto; razonamiento interno oculto correctamente | T3 CPU sí; T4 pendiente | HF: other (revisar) |
| `lfm2.5-230m` | `7bbd90384d3d` | Perfil rápido CPU y OpenCL | Banco de conversación de cuatro turnos | HF: other (revisar) |
| `mistral-7b` | `14850c84ff9f` | T3 CPU automatizado; hash exacto | T3 CPU sí; T4 pendiente | HF: no declarada |
| `codellama-7b` | `0701500c591c` | T3 CPU automatizado con `manual:llama2`; hash exacto | T3 CPU sí; T4 pendiente | HF: Llama 2 |
| `phi4-14b` | `009aba717c09` | T3 CPU automatizado; hash exacto | T3 CPU sí; T4 pendiente | HF: MIT |
| `gemma2-9b` | `13b2a7b4115b` | T3 CPU automatizado; hash exacto | T3 CPU sí; T4 pendiente | HF: Gemma |

Dieciocho modelos tienen T3 CPU automatizado con hash de catálogo coincidente:
`gemma3-4b`, `llama-3.2-3b`, `qwen2.5-1.5b`, `smollm2-360m`,
`qwen2.5-coder-0.5b`, `qwen2.5-0.5b`, `llama-3.2-1b`, `qwen2.5-coder-1.5b`,
`qwen2.5-3b`, `phi4-mini`, `qwen3-4b`, `minicpm3-4b`, `mistral-7b`,
`qwen2.5-coder-7b`, `gemma2-9b`, `phi4-14b`, `lfm2.5-8b-a1b` y
`codellama-7b` (este último con `manual:llama2`). Cubre dos turnos, UTF-8, proyecto/RAG, `code`, `title` y
`plan`. Qwen 2.5 1.5B también completó el T3 en CUDA con 4 capas; Gemma 3 y
Llama 3.2 3B agotaron VRAM a 2 capas. SmolLM3 3B, Qwen3.5 4B y Qwen3 8B
mostraron marcadores `<think>` visibles y no se consideran aptos para RF-03
hasta manejar razonamiento. DeepSeek Coder 6.7B no incluye plantilla; con
`manual:deepseek` genera pero introduce U+FFFD en el código, así que sigue
bloqueado. SmolLM2 y Llama 3.2 1B dieron respuestas repetitivas. LFM2.5 8B A1B
es un modelo de razonamiento; el motor oculta sus bloques `<think>` y el límite
de tokens se amplió en título, código y plan para que la respuesta final quepa.
Los 22 modelos tienen alguna prueba T3: 18 válidos y 4 bloqueados. Evidencias:
[Gemma 3](evidencias/t3-gemma3-cpu-2026-12-06.json),
[Llama 3.2 3B](evidencias/t3-llama-3.2-3b-cpu-2026-12-06.json),
[Qwen 2.5 1.5B](evidencias/t3-qwen2.5-1.5b-cpu-2026-12-06.json),
[SmolLM2](evidencias/t3-smollm2-360m-cpu-2026-12-06.json),
[Qwen Coder 0.5B](evidencias/t3-qwen2.5-coder-0.5b-cpu-2026-12-06.json),
[Qwen 2.5 0.5B](evidencias/t3-qwen2.5-0.5b-cpu-2026-12-06.json),
[Llama 3.2 1B](evidencias/t3-llama-3.2-1b-cpu-2026-12-06.json),
[Qwen Coder 1.5B](evidencias/t3-qwen2.5-coder-1.5b-cpu-2026-12-06.json),
[Qwen 2.5 3B](evidencias/t3-qwen2.5-3b-cpu-2026-12-06.json),
[Phi-4 mini](evidencias/t3-phi4-mini-cpu-2026-12-06.json),
[Qwen3 4B](evidencias/t3-qwen3-4b-cpu-2026-12-06.json),
[MiniCPM3 4B](evidencias/t3-minicpm3-4b-cpu-2026-12-06.json),
[Mistral 7B](evidencias/t3-mistral-7b-cpu-2026-12-06.json),
[Qwen Coder 7B](evidencias/t3-qwen2.5-coder-7b-cpu-2026-12-06.json),
[Gemma 2 9B](evidencias/t3-gemma2-9b-cpu-2026-12-06.json),
[Phi-4 14B](evidencias/t3-phi4-14b-cpu-2026-12-06.json),
[LFM2.5 8B A1B](evidencias/t3-lfm2.5-8b-a1b-cpu-2026-12-08.json),
[CodeLlama 7B](evidencias/t3-codellama-7b-cpu-2026-12-06.json),
[Qwen CUDA](evidencias/t3-qwen2.5-1.5b-cuda-4capas-2026-12-06.json),
[Gemma OOM](evidencias/cuda-oom-gemma3-2capas-2026-12-06.json),
[Llama OOM](evidencias/cuda-oom-llama-3.2-3b-2capas-2026-12-06.json),
[Qwen3.5 marcadores](evidencias/marcadores-qwen3.5-4b-2026-12-06.json),
[SmolLM3 marcadores](evidencias/marcadores-smollm3-3b-2026-12-06.json),
[Qwen3 8B marcadores](evidencias/marcadores-qwen3-8b-2026-12-06.json),
[DeepSeek U+FFFD](evidencias/utf8-deepseek-coder-6.7b-2026-12-06.json),
[DeepSeek sin plantilla](evidencias/incompatible-deepseek-coder-6.7b-2026-12-06.json) y
[CodeLlama sin plantilla](evidencias/incompatible-codellama-7b-2026-12-06.json).
T4 completo sigue pendiente.

Para cerrar una fila ejecutar, como mínimo:

1. Verificar SHA-256, revisión, plantilla y licencia del archivo descargado.
2. Cargar en CPU con RAM suficiente; generar un saludo, dos turnos, un caso UTF-8,
   un prompt con RAG, `code`, `title` y `plan`. Confirmar salida no vacía, EOG y
   ausencia de marcadores de formato, sin confundir truncamiento con final natural.
3. Repetir en el backend GPU declarado con recursos suficientes, después con
   contexto/lote largo y las combinaciones KV que se vayan a anunciar como soportadas.
4. Provocar un fallo controlado de recursos; comprobar diagnóstico, proceso y
   preservación de conversaciones. Una prueba fallida no entra en medias de velocidad.
5. Guardar prompts, respuestas y logs, hashes de modelo/binario, uso de recursos,
   parámetros y fecha. Resolver o etiquetar como incompatible cualquier combinación
   que no pase; no extrapolar desde otra cuantización o conversión.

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
| `deepseek-coder-6.7b` | DeepSeek-Coder-6.7B-Instruct | other (revisar) | [Abrir](https://huggingface.co/TheBloke/deepseek-coder-6.7B-instruct-GGUF) | Pendiente; revisar términos |
| `qwen2.5-coder-7b` | Qwen2.5-Coder-7B-Instruct | Apache-2.0 | [Abrir](https://huggingface.co/bartowski/Qwen2.5-Coder-7B-Instruct-GGUF) | Pendiente de confirmar uso/redistribución |
| `qwen3-8b` | Qwen3-8B-Instruct | Apache-2.0 | [Abrir](https://huggingface.co/Qwen/Qwen3-8B-GGUF) | Pendiente de confirmar uso/redistribución |
| `lfm2.5-8b-a1b` | LFM2.5-8B-A1B | other (revisar) | [Abrir](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF) | Pendiente; revisar LFM Open License 1.0 |
| `lfm2.5-230m` | LFM2.5-230M | other (revisar) | [Ficha del modelo](https://huggingface.co/LiquidAI/LFM2.5-230M-GGUF) | Pesos separados de Julia |
| `mistral-7b` | Mistral-7B-Instruct-v0.3 | No declarada | [Abrir](https://huggingface.co/MaziyarPanahi/Mistral-7B-Instruct-v0.3-GGUF) | Pendiente; revisar términos |
| `codellama-7b` | CodeLlama-7B-Instruct | Llama 2 | [Abrir](https://huggingface.co/TheBloke/CodeLlama-7B-Instruct-GGUF) | Pendiente de confirmar uso/redistribución |
| `phi4-14b` | Phi-4-14B | MIT | [Abrir](https://huggingface.co/bartowski/phi-4-GGUF) | Pendiente de confirmar uso/redistribución |
| `gemma2-9b` | Gemma-2-9B-It | Gemma | [Abrir](https://huggingface.co/bartowski/gemma-2-9b-it-GGUF) | Pendiente de confirmar uso/redistribución |

### Checklist antes de distribuir o anunciar compatibilidad

1. Abrir la model card del repositorio original, no solo el mirror GGUF, y leer la licencia completa.
2. Confirmar permiso de uso comercial, redistribución de derivados y requisitos de atribución.
3. Conservar avisos, nombres y enlaces exigidos; no eliminar metadatos de licencia.
4. Registrar la fecha, revisión y SHA-256 del archivo usado para la prueba.
5. Si la licencia es `other` o no está declarada, tratar el modelo como **no aprobado** hasta revisión humana.
6. No incluir pesos de modelos en el `.deb` ni en artefactos del repositorio.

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
- [julia-fmt.log](evidencias/continuacion-sdd/julia-fmt.log)
- [julia-tests.log](evidencias/continuacion-sdd/julia-tests.log)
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
