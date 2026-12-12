# SDD maestro de Julia

## Aplicación y alcance

Julia es una aplicación de escritorio en C++17 y Qt 6 Widgets con inferencia local GGUF. El arranque del repositorio ejecuta la interfaz y el motor C++. La aplicación puede crearse e instalarse con CMake sin Cargo, Python ni GTK.

El directorio [qt](../qt) contiene la interfaz, el protocolo, las pruebas y el motor. La base anterior de Python/GTK y Rust sigue en el repositorio para compatibilidad con voz, memorias MV2 y el empaquetado histórico. El corte definitivo exige acreditar la paridad de esas funciones.

## Compilación y primer arranque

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

El objetivo `julia-qt` construye los dos motores y sus utilidades. Para instalar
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

Los [turnos del 9 de diciembre](evidencias/latencia-opencl-2026-12-09.jsonl)
y su [resumen](evidencias/latencia-opencl-2026-12-09-resumen.json) documentan
el funcionamiento anterior de LFM2.5-230M en la UHD 620.

Al iniciar sin modelo, abre **Motor → Modelos**. Puedes elegir **Abrir GGUF** para un archivo local o descargar uno del catálogo y pulsar **Verificar y usar**. Las descargas del catálogo se verifican con SHA-256 antes de la activación. Los pesos se distribuyen por separado, con las licencias de sus repositorios originales.

## Paquete Debian

El flujo de publicación compila Julia Qt con inference-engine para CPU y OpenCL y con llama.cpp para compatibilidad. El paquete `julia-qt` registra el lanzador **Julia** e instala ambos motores, el descargador, el inspector MV2 y el SDD. CPack calcula las dependencias de las bibliotecas enlazadas. El paquete conserva el nombre distinto de `julia-voz` para permitir consultar los datos antiguos desde ambas aplicaciones.

```bash
cmake -S qt -B .build/qt-package -DCMAKE_BUILD_TYPE=Release -DJULIA_ENABLE_DEB=ON
cmake --build .build/qt-package --parallel 4
cpack --config .build/qt-package/CPackConfig.cmake -B dist/qt-deb
scripts/ci/check-qt-deb.sh dist/qt-deb/julia-qt_*.deb
```

La comprobación extrae el paquete a un directorio temporal, consulta el catálogo, genera dos respuestas con el motor instalado y arranca Qt sin pantalla. Para instalar el resultado en el sistema, usa `sudo apt install ./dist/qt-deb/julia-qt_<versión>_<arquitectura>.deb`. `crear-deb.sh` conserva la receta histórica de `julia-voz`.

## Interfaz

| Menú | Acciones |
| --- | --- |
| Conversación | Crear, renombrar e importar conversaciones anteriores, o exportar el texto del chat a una memoria MV2 nueva. El selector bajo la cabecera cambia de conversación. |
| Motor | Elegir el GGUF y el backend disponible, reiniciar el motor y detener la tarea activa. |
| Proyecto | Elegir carpeta, listar, leer y crear archivos, indexar texto y activar propuestas de herramientas. |
| Vista | Expandir el razonamiento en todas las respuestas o activar la lectura en voz alta. Cada respuesta tiene su propio control de razonamiento. |

La entrada acepta Intro para enviar y Mayús+Intro para insertar un salto de línea. La conversación admite texto, código e imágenes adjuntas para visualización. La inferencia actual recibe texto. Los menús usan iconos de Qt y el botón **Detener** permanece accesible durante la operación.

Las imágenes originales se conservan en [qt/assets](../qt/assets) y CMake las incorpora como recursos de Qt. `Julia1.jpg` es el icono y se muestra al cargar. `Julia2.jpeg` se usa con el motor fuera de servicio. Julia aparece sonriendo cuando el motor está listo, pensando durante la generación, señalando en el selector de modelos y en el escritorio durante la indexación.

### Rendimiento y razonamiento

El pie del chat presenta el número de tokens y la velocidad de la última generación medida. La tasa divide los tokens emitidos por el tiempo de decodificación, sin sumar la preparación del prompt. Incluye los tokens de razonamiento que haya emitido el modelo. Un motor sin métricas deja el indicador inicial vacío.

Se admite el formato `<think>…</think>` al comienzo de la respuesta. Si la plantilla termina dentro del bloque, el motor conserva el delimitador inicial. Si se agota el presupuesto antes del cierre, el fragmento queda plegado. El bloque se guarda junto a la respuesta, se muestra como texto escapado y se excluye del historial enviado al modelo. El control se ofrece únicamente cuando hay texto de razonamiento emitido. La disponibilidad depende del GGUF y su plantilla.

### Dictado y lectura en voz alta

**Vista → Leer respuestas en voz alta** envía las nuevas respuestas en español a Speech Dispatcher mediante `spd-say`. Lee el texto visible de la respuesta. Esta opción empieza desactivada al abrir Julia y requiere el paquete opcional `speech-dispatcher` y una salida de audio operativa.

El botón **Dictar** capta audio local mediante PulseAudio o PipeWire con compatibilidad PulseAudio. Se puede parar con **Terminar dictado** y la grabación se limita a dos minutos. Julia inserta el texto en el borrador para revisarlo antes del envío. Requiere `parec` y `pactl` del paquete `pulseaudio-utils`, la biblioteca Vosk y un modelo de voz. Usa los recursos instalados por el MVP o las rutas `JULIA_VOSK_LIB` y `JULIA_VOSK_MODEL`. `JULIA_AUDIO_SOURCE` permite elegir una fuente explícita.

## Motor de inferencia

```text
julia-qt → QProcess → julia-inference-engine → ihengine_core (CPU, OpenCL)
                    ↘ julia-engine-cpp → llama.cpp
julia-qt → julia-model-download → catálogo fijado por revisión y SHA-256
```

Las dos variantes implementan el mismo protocolo JSON Lines por entrada y salida estándar. Cada binario integra un motor. Qt mantiene el bucle de interfaz separado y permite reiniciar o cambiar el modelo mediante el ciclo de vida del proceso. Hay una petición activa y se puede encolar un mensaje mientras carga el modelo.

- **inference-engine.** `qt/engine/ih_session.cpp` conecta el lector GGUF, tokenizer, plantilla, generación y caché del motor integrado. `JULIA_INFERENCE_BACKEND` permite `cpu`, `opencl_gen9` o `auto`. `JULIA_INFERENCE_DEVICE` permite indicar dispositivo. El planificador aplica una gramática JSON Schema.
- **llama.cpp.** `qt/engine/main.cpp` integra la dependencia incluida. CPU portátil por defecto. CUDA se habilita con `-DJULIA_CPP_CUDA=ON` en un entorno con su toolkit y se solicitan capas mediante `JULIA_N_GPU_LAYERS`. La respuesta del planificador se valida en Qt.
- **Protocolo.** Solicitudes `chat`, `plan`, `code`, `title`, `project`, `catalog` y `quit`. Eventos `ready`, `status`, `delta`, `answer`, `plan`, `title`, `done`, `catalog` y `error`. Las respuestas de generación incluyen `generated_tokens` y `generation_seconds`. Las solicitudes de planificación y titulación conservan su identificador.

`JULIA_CPP_CONTEXT`, `JULIA_CPP_MAX_TOKENS`, `ATEN_THREADS` y `ATEN_N_BATCH` ajustan el contexto, el presupuesto, los hilos y el tamaño de lote. El cargador lee los campos compatibles de `JULIA_HOME/config.json`; `JULIA_CPP_MODEL` permite iniciar con un GGUF explícito. `JULIA_QT_HOME` aísla conversaciones, ajustes e índice de la interfaz. Por compatibilidad, la ubicación predeterminada de Qt mantiene el nombre `julia-qt-preview`.

## Datos y compatibilidad

- El historial JSON se guarda de forma atómica. La importación de conversaciones anteriores conserva los originales, evita duplicados por identificador y puede repetirse. También se admite el historial anterior de la vista previa.
- Las propuestas de herramientas se limitan a listar, leer y crear archivos en el proyecto elegido. Cada ejecución exige confirmación; la creación preserva los archivos existentes. El flujo detiene propuestas repetidas y admite un máximo de cuatro operaciones.
- El índice C++ añade documentos de texto a un almacenamiento separado. Puede consultar un índice JSONL anterior en solo lectura mediante `JULIA_CPP_KNOWLEDGE_DIR`, con sus exclusiones.
- `julia-mv2-inspect` comprueba la estructura externa MV2 2.1, la integridad BLAKE3 de la tabla y los registros WAL, y el SHA-256 del manifiesto cuando existe. También informa de los registros posteriores al último punto de control. El cálculo usa el [formato del WAL en memvid-core](https://raw.githubusercontent.com/memvid/memvid/main/src/io/wal.rs). La exportación y recreación de frames confirmados se describen en la sección siguiente. La edición de memorias existentes y la recuperación del WAL siguen pendientes.
- Otras integraciones de escritorio del MVP siguen en el flujo anterior. Para retirar esa base hacen falta pruebas de voz, datos cruzados, actualización y desinstalación, recuperación ante falla de escritura y validación del hardware soportado.

### Leer y escribir memorias MV2 nuevas

```bash
umask 077
julia-mv2-inspect --export-frames /ruta/a/una/copia/de/memory > frames.json
julia-mv2-inspect --recreate-memory frames.json /ruta/a/memoria-nueva
```

La exportación lee los frames activos y confirmados de los segmentos del manifiesto. Comprueba sus hashes y conserva los bytes exactos del contenido en `contenido_base64`, con descompresión Zstandard cuando corresponde. El archivo JSON puede contener conversaciones y otros datos privados. El lector devuelve un error si hay registros WAL pendientes o metadatos de un formato que todavía no está soportado.

La recreación escribe segmentos confirmados y un manifiesto con tamaños y SHA-256 recién calculados. Si la exportación incluye el índice JSONL de conocimiento y sus exclusiones, los copia byte a byte. El directorio se publica una vez preparado y el destino debe ser nuevo.

**Conversación → Exportar texto a una memoria MV2** escribe una memoria nueva con los mensajes visibles del usuario y Julia. Para escribir un solo segmento, usa `julia-mv2-inspect --write-segment LISTA_DE_FRAMES.json SEGMENTO_NUEVO.mv2`. La lista usa los campos `timestamp`, `contenido_base64` y, opcionalmente, `uri`, `titulo` y `etiquetas` del exportador.

El escritor conserva el contenido de los frames activos y los campos anteriores. Las estructuras internas de búsqueda, los metadatos multimedia y los frames eliminados o sustituidos quedan fuera de la recreación. La edición in situ, la recuperación del WAL y la compatibilidad con el resto de variantes MV2 siguen pendientes. El formato usa bincode de enteros fijos en orden little-endian. [Codificación de la TOC en memvid-core](https://docs.rs/crate/memvid-core/latest/source/src/toc.rs).

## Verificación de Qt

```bash
cmake -S qt -B .build/qt-verificacion -DCMAKE_BUILD_TYPE=Release
cmake --build .build/qt-verificacion --parallel 4
ctest --test-dir .build/qt-verificacion --output-on-failure
```

En CI sin pantalla, las pruebas de widgets usan Qt offscreen. Para probar un GGUF real, proporciona `JULIA_TEST_BACKEND`, `JULIA_CPP_MODEL` y un `JULIA_HOME` aislado al test `real-model`. Valida por separado CPU, OpenCL y CUDA con el hardware correspondiente y registra modelo, revisión, parámetros y tokens medidos. Los informes anteriores de Python/Rust son evidencia histórica.

## Dependencias y licencias

BLAKE3 C 1.8.9 procede de la distribución oficial de [BLAKE3](https://github.com/BLAKE3-team/BLAKE3). Se incluyen la ruta portátil y el despachador, con los tres archivos de licencia del proveedor en [qt/third_party/blake3](../qt/third_party/blake3). La dependencia llama.cpp conserva su documentación y licencias bajo [su árbol de proveedor](../memvid-agent-core/llama-cpp-turboquant).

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

### 4. Matriz de los 22 modelos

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
- [incompatible-codellama-7b-2026-12-06.json](evidencias/incompatible-codellama-7b-2026-12-06.json)
- [incompatible-deepseek-coder-6.7b-2026-12-06.json](evidencias/incompatible-deepseek-coder-6.7b-2026-12-06.json)
- [integracion-sdd-checks.json](evidencias/integracion-sdd-checks.json)
- [marcadores-qwen3-8b-2026-12-06.json](evidencias/marcadores-qwen3-8b-2026-12-06.json)
- [marcadores-qwen3.5-4b-2026-12-06.json](evidencias/marcadores-qwen3.5-4b-2026-12-06.json)
- [marcadores-smollm3-3b-2026-12-06.json](evidencias/marcadores-smollm3-3b-2026-12-06.json)
- [modelos-locales-verificacion.json](evidencias/modelos-locales-verificacion.json)
- [paquete-cpu-generico.json](evidencias/paquete-cpu-generico.json)
- [paquete-cuda-turbo3.json](evidencias/paquete-cuda-turbo3.json)
- [paquete-sdd-2026-12-06.json](evidencias/paquete-sdd-2026-12-06.json)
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
